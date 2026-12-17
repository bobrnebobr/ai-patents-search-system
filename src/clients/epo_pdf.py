import re
from asyncio import to_thread
from io import BytesIO
from xml.etree import ElementTree

import httpx
from pypdf import PdfReader, PdfWriter
from pypdf.errors import PdfReadError

from src.clients.epo import EpoClient, EpoError
from src.clients.errors import (
    UpstreamBadResponseError,
    UpstreamTimeoutError,
    UpstreamUnavailableError,
)

EPS_ROOT = "https://data.epo.org/publication-server/rest/v1.2/patents"
OPS_ROOT = "https://ops.epo.org/3.2/rest-services/published-data"
MAX_PDF_BYTES = 16 * 1024 * 1024
MAX_OPS_PAGES = 100
PUBLICATION_ID = re.compile(r"([A-Z]{2})([0-9]{4,14})([A-Z][0-9]?)", re.ASCII)


class EpoPdfUnavailableError(RuntimeError):
    """The selected publication has no downloadable PDF in this configuration."""


def _assemble_pdf(pages: list[bytes]) -> bytes:
    output = BytesIO()
    try:
        with PdfWriter() as writer:
            for data in pages:
                reader = PdfReader(BytesIO(data))
                if len(reader.pages) != 1:
                    raise UpstreamBadResponseError("EPO OPS returned an invalid PDF page")
                writer.add_page(reader.pages[0])
            writer.write(output)
    except (PdfReadError, ValueError, RecursionError) as error:
        raise UpstreamBadResponseError("EPO OPS returned a damaged PDF page") from error
    if output.tell() > MAX_PDF_BYTES:
        raise EpoPdfUnavailableError("The PDF exceeds the download size limit.")
    return output.getvalue()


class EpoPdfClient:
    def __init__(self, http: httpx.AsyncClient, ops: EpoClient | None = None) -> None:
        self._http = http
        self._ops = ops

    async def download(self, publication_id: str) -> bytes:
        match = PUBLICATION_ID.fullmatch(publication_id)
        if match is None:
            raise EpoPdfUnavailableError(
                "A full publication identifier including its kind is required."
            )
        office, number, kind = match.groups()
        try:
            if office == "EP":
                return await self._read_pdf(f"{EPS_ROOT}/EP{number.zfill(7)}NW{kind}/document.pdf")
            return await self._download_ops(office, number, kind)
        except httpx.TimeoutException as error:
            raise UpstreamTimeoutError("EPO PDF request timed out") from error
        except httpx.RequestError as error:
            raise UpstreamUnavailableError("EPO PDF service is unavailable") from error
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            if status in {401, 403, 429} or status >= 500:
                raise UpstreamUnavailableError(
                    "EPO PDF service denied or deferred the request"
                ) from error
            raise UpstreamBadResponseError("EPO PDF service rejected the request") from error
        except EpoError as error:
            raise UpstreamUnavailableError("EPO OPS could not authorize the request") from error

    async def _read(
        self,
        url: str,
        headers: dict[str, str],
        limit: int,
        *,
        ops: EpoClient | None = None,
    ) -> bytes:
        for attempt in range(2 if ops else 1):
            if ops:
                headers = {
                    **headers,
                    "Authorization": f"Bearer {await ops.access_token(refresh=bool(attempt))}",
                }
            async with self._http.stream("GET", url, headers=headers) as response:
                if response.status_code == 401 and ops and attempt == 0:
                    continue
                if response.status_code == 404:
                    raise EpoPdfUnavailableError("EPO has no PDF for this publication.")
                response.raise_for_status()
                data = bytearray()
                async for chunk in response.aiter_bytes(chunk_size=65536):
                    if len(data) + len(chunk) > limit:
                        raise EpoPdfUnavailableError("The PDF exceeds the download size limit.")
                    data.extend(chunk)
                return bytes(data)
        raise UpstreamUnavailableError("EPO OPS could not authorize the request")

    async def _read_pdf(
        self,
        url: str,
        *,
        ops: EpoClient | None = None,
        page: int | None = None,
        limit: int = MAX_PDF_BYTES,
    ) -> bytes:
        headers = {"Accept": "application/pdf"}
        if page is not None:
            headers["X-OPS-Range"] = str(page)
        data = await self._read(url, headers, limit, ops=ops)
        if not data.startswith(b"%PDF-") or not data.rstrip().endswith(b"%%EOF"):
            raise UpstreamBadResponseError("EPO returned a response that is not a complete PDF")
        return data

    async def _download_ops(self, office: str, number: str, kind: str) -> bytes:
        if self._ops is None:
            raise EpoPdfUnavailableError(
                "Non-EP PDFs require EPO OPS credentials (EPO_OPS_CONSUMER_KEY and "
                "EPO_OPS_CONSUMER_SECRET)."
            )
        reference = f"{office}.{number}.{kind}"
        payload = await self._read(
            f"{OPS_ROOT}/publication/docdb/{reference}/images",
            {"Accept": "application/ops+xml"},
            256 * 1024,
            ops=self._ops,
        )
        # Match the exact publication and full document, not a thumbnail or a family member.
        image_path = f"{office}/{number}/{kind}/fullimage"
        try:
            root = ElementTree.fromstring(payload)
            instance = next(
                (
                    item
                    for item in root.iter("{http://ops.epo.org}document-instance")
                    if item.get("link") in {image_path, f"published-data/images/{image_path}"}
                    and item.get("desc") == "FullDocument"
                    and item.get("system") == "ops.epo.org"
                ),
                None,
            )
            if instance is None:
                raise EpoPdfUnavailableError("EPO OPS has no full PDF for this publication.")
            count = int(instance.attrib["number-of-pages"])
            if count <= 0:
                raise ValueError("Invalid page count")
        except (ElementTree.ParseError, KeyError, ValueError) as error:
            raise UpstreamBadResponseError("EPO OPS returned invalid image metadata") from error
        if count > MAX_OPS_PAGES:
            raise EpoPdfUnavailableError("The PDF exceeds the download page limit.")

        pages = []
        remaining = MAX_PDF_BYTES
        for page in range(1, count + 1):
            data = await self._read_pdf(
                f"{OPS_ROOT}/images/{image_path}.pdf", ops=self._ops, page=page, limit=remaining
            )
            remaining -= len(data)
            pages.append(data)
        return await to_thread(_assemble_pdf, pages)
