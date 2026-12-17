import asyncio
import json
import re
from asyncio import Lock
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from time import monotonic
from xml.etree import ElementTree as ET

import httpx

TOKEN_URL = "https://ops.epo.org/3.2/auth/accesstoken"
OPS_ROOT = "https://ops.epo.org/3.2/rest-services/published-data"
SEARCH_URL = f"{OPS_ROOT}/search/biblio"
PAGE_SIZE = 100
MAX_RESULTS_PER_QUERY = 2_000
MAX_RETRIES = 6
RETRYABLE_STATUSES = {429, 500, 502, 503, 504}


class EpoError(RuntimeError):
    pass


class EpoResponseTooLargeError(EpoError):
    pass


class EpoChallengeError(EpoError):
    def __init__(self) -> None:
        super().__init__("OPS returned a Cloudflare challenge (HTTP 403).")


def _name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _children(node: ET.Element | None, name: str) -> list[ET.Element]:
    return [child for child in node if _name(child.tag) == name] if node is not None else []


def _first(node: ET.Element | None, name: str) -> ET.Element | None:
    return next(iter(_children(node, name)), None)


def _attr(node: ET.Element, name: str) -> str | None:
    return next((value for key, value in node.attrib.items() if _name(key) == name), None)


def _text(node: ET.Element | None) -> str:
    return " ".join("".join(node.itertext()).split()) if node is not None else ""


@dataclass(frozen=True)
class LocalizedText:
    language: str
    text: str


def _localized(node: ET.Element | None, name: str) -> tuple[LocalizedText, ...]:
    return tuple(
        LocalizedText(_attr(child, "lang") or "", _text(child)) for child in _children(node, name)
    )


def _no_results(root: ET.Element) -> bool:
    fault = root if _name(root.tag) == "fault" else None
    if _name(root.tag) == "world-patent-data":
        fault = _first(root, "fault")
    return _text(_first(fault, "code")) == "SERVER.EntityNotFound"


def _badgerfish_element(tag: str, value: object) -> ET.Element:
    element = ET.Element(tag.rsplit(":", 1)[-1])
    if not isinstance(value, dict):
        if isinstance(value, str):
            element.text = value
            return element
        raise ValueError(f"Invalid OPS JSON element {tag}")
    for key, child in value.items():
        if key == "@xmlns":
            continue
        if key == "$" or key.startswith("@"):
            if not isinstance(child, (str, int)) or isinstance(child, bool):
                raise ValueError(f"Invalid OPS JSON value for {key}")
            if key == "$":
                element.text = str(child)
            else:
                element.set(key[1:].rsplit(":", 1)[-1], str(child))
        else:
            for item in child if isinstance(child, list) else [child]:
                nested = _badgerfish_element(key, item)
                if nested.tag == "p":
                    nested.tail = " "
                element.append(nested)
    return element


def _json_root(content: bytes) -> ET.Element:
    data = json.loads(content)
    if not isinstance(data, dict) or len(data) != 1:
        raise ValueError("OPS JSON must contain a single root element")
    tag, value = next(iter(data.items()))
    return _badgerfish_element(tag, value)


def _is_json(content: bytes) -> bool:
    return content.removeprefix(b"\xef\xbb\xbf").lstrip().startswith((b"{", b"["))


def _is_no_results(content: bytes) -> bool:
    try:
        root = _json_root(content) if _is_json(content) else ET.fromstring(content)
        return _no_results(root)
    except (ET.ParseError, ValueError, RecursionError):
        return False


@dataclass(frozen=True)
class Publication:
    epodoc: str
    country: str
    number: str
    kind: str
    published: str
    family_id: str | None
    titles: tuple[LocalizedText, ...]
    abstracts: tuple[LocalizedText, ...]

    @classmethod
    def from_document(cls, document: ET.Element) -> "Publication":
        biblio = _first(document, "bibliographic-data")
        reference = _first(biblio, "publication-reference")
        document_ids = {
            _attr(item, "document-id-type"): item for item in _children(reference, "document-id")
        }
        docdb = document_ids.get("docdb")
        epodoc = document_ids.get("epodoc")
        return cls(
            epodoc=_text(_first(epodoc, "doc-number")),
            country=_text(_first(docdb, "country")) or _attr(document, "country") or "",
            number=_text(_first(docdb, "doc-number")) or _attr(document, "doc-number") or "",
            kind=_text(_first(docdb, "kind")) or _attr(document, "kind") or "",
            published=_text(_first(docdb, "date")) or _text(_first(epodoc, "date")),
            family_id=_attr(document, "family-id"),
            titles=_localized(biblio, "invention-title"),
            abstracts=_localized(document, "abstract"),
        )


@dataclass(frozen=True)
class EpoPage:
    content: bytes
    total: int
    end: int
    publications: tuple[Publication, ...]

    @property
    def is_json(self) -> bool:
        return _is_json(self.content)

    @classmethod
    def parse(cls, content: bytes, begin: int, requested_end: int) -> "EpoPage":
        is_json = _is_json(content)
        try:
            root = _json_root(content) if is_json else ET.fromstring(content)
        except (ET.ParseError, ValueError, RecursionError) as error:
            raise EpoError(f"Invalid OPS response: {error}") from error
        search = next((node for node in root.iter() if _name(node.tag) == "biblio-search"), None)
        if search is None:
            if begin == 1 and _no_results(root):
                return cls(content, 0, 0, ())
            raise EpoError("OPS response has no bibliographic search result")
        try:
            total = int(search.attrib["total-result-count"])
        except (KeyError, ValueError) as error:
            raise EpoError("OPS response has no valid result count") from error
        documents = [node for node in search.iter() if _name(node.tag) == "exchange-document"]
        if is_json:
            try:
                declared_count = int(search.attrib.get("publications-count", len(documents)))
            except ValueError as error:
                raise EpoError("OPS response has no valid publications count") from error
            if declared_count != len(documents) or (total == 0 and documents):
                raise EpoError("OPS publications count does not match the page")
        if total == 0 and begin == 1:
            return cls(content, 0, 0, ())
        result_range = _first(search, "range")
        publications = tuple(Publication.from_document(node) for node in documents)
        if result_range is None:
            raise EpoError("OPS response has no result range")
        try:
            actual_begin, actual_end = (int(result_range.attrib[key]) for key in ("begin", "end"))
        except (KeyError, ValueError) as error:
            raise EpoError("OPS response has no valid result range") from error
        end = min(actual_end, total)
        if actual_begin != begin or not begin <= end <= requested_end:
            raise EpoError(
                f"OPS returned invalid range {actual_begin}-{actual_end} for {begin}-"
                f"{requested_end} (total {total})"
            )
        if is_json and (
            len(publications) != end - begin + 1
            or any(not item.epodoc and not (item.country and item.number) for item in publications)
        ):
            raise EpoError("OPS JSON publications do not match the requested page")
        return cls(content, total, end, publications)


def _retry_delay(response: httpx.Response | None, attempt: int, throttle_name: str) -> float:
    backoff = min(2**attempt, 60)
    if response is None or not (value := response.headers.get("Retry-After")):
        return backoff
    try:
        seconds = float(value)
        if re.search(
            rf"\b{throttle_name}=black:", response.headers.get("X-Throttling-Control", "")
        ):
            # OPS sends a millisecond countdown for its own throttling response.
            seconds /= 1000
    except ValueError:
        try:
            seconds = (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds()
        except (ValueError, TypeError):
            return backoff
    return max(seconds, backoff)


class EpoClient:
    def __init__(
        self,
        http: httpx.AsyncClient,
        key: str,
        secret: str,
        interval_seconds: float,
        *,
        compact: bool = False,
    ) -> None:
        self.http = http
        self.credentials = (key, secret)
        self.interval_seconds = interval_seconds
        self.compact = compact
        self.compact_headers = (
            {"Accept": "application/json", "Accept-Encoding": "gzip", "Connection": "close"}
            if compact
            else {}
        )
        self.next_request = 0.0
        self._request_lock = Lock()
        self.token = ""
        self.refresh_at = 0.0

    @staticmethod
    def _reject_challenge(response: httpx.Response) -> None:
        if response.status_code == 403 and response.headers.get("cf-mitigated") == "challenge":
            raise EpoChallengeError

    async def _authorize(self) -> None:
        async with self.http.stream(
            "POST",
            TOKEN_URL,
            auth=self.credentials,
            data={"grant_type": "client_credentials"},
            headers=self.compact_headers,
        ) as response:
            self._reject_challenge(response)
            await response.aread()
            response.raise_for_status()
            payload = response.json()
        self.token = payload.get("access_token", "")
        if not self.token:
            raise EpoError("OPS did not return an access token")
        lifetime = float(payload.get("expires_in", 1200))
        self.refresh_at = monotonic() + max(lifetime - 60, lifetime / 2)

    async def access_token(self, *, refresh: bool = False) -> str:
        if refresh or monotonic() >= self.refresh_at:
            await self._authorize()
        return self.token

    async def _get(
        self,
        url: str,
        headers: dict[str, str],
        *,
        params: dict[str, str] | None = None,
        byte_limit: int | None = None,
        throttle_name: str,
    ) -> tuple[httpx.Response, bytes]:
        self.next_request = monotonic() + self.interval_seconds
        async with self.http.stream(
            "GET",
            url,
            params=params,
            headers={**headers, "Authorization": f"Bearer {self.token}"},
            follow_redirects=False,
        ) as response:
            self._reject_challenge(response)
            try:
                if byte_limit is None:
                    body = await response.aread()
                elif response.is_success:
                    data = bytearray()
                    async for chunk in response.aiter_bytes(chunk_size=65536):
                        if len(data) + len(chunk) > byte_limit:
                            raise EpoResponseTooLargeError("OPS response exceeds the size limit")
                        data.extend(chunk)
                    body = bytes(data)
                else:
                    body = b""
            finally:
                throttle = response.headers.get("X-Throttling-Control", "")
                if match := re.search(
                    rf"\b{throttle_name}=(?:green|yellow|red):([1-9][0-9]*)", throttle
                ):
                    self.next_request = max(
                        self.next_request, monotonic() + 60 / int(match.group(1))
                    )
        return response, body

    async def _request_with_retries(
        self, send: Callable[[], Awaitable[tuple[httpx.Response, bytes]]], throttle_name: str
    ) -> tuple[httpx.Response, bytes]:
        async with self._request_lock:
            return await self._retry(send, throttle_name)

    async def _retry(
        self, send: Callable[[], Awaitable[tuple[httpx.Response, bytes]]], throttle_name: str
    ) -> tuple[httpx.Response, bytes]:
        refreshed = False
        for attempt in range(MAX_RETRIES):
            try:
                await asyncio.sleep(max(0, self.next_request - monotonic()))
                await self.access_token()
                response, body = await send()
                if response.status_code == 401 and not refreshed and attempt < MAX_RETRIES - 1:
                    self.refresh_at = 0
                    refreshed = True
                    continue
                if response.status_code != 404:
                    response.raise_for_status()
                return response, body
            except httpx.TransportError:
                if attempt == MAX_RETRIES - 1:
                    raise
                self.next_request = max(
                    self.next_request, monotonic() + _retry_delay(None, attempt, throttle_name)
                )
            except httpx.HTTPStatusError as error:
                response = error.response
                rate_limited = response.status_code == 403 and "Retry-After" in response.headers
                retryable = response.status_code in RETRYABLE_STATUSES or rate_limited
                if retryable:
                    self.next_request = max(
                        self.next_request,
                        monotonic() + _retry_delay(response, attempt, throttle_name),
                    )
                if attempt == MAX_RETRIES - 1 or not retryable:
                    raise
        raise EpoError("OPS page could not be retrieved")

    async def fetch(self, query: str, begin: int, end: int) -> EpoPage:
        if not (1 <= begin <= end <= MAX_RESULTS_PER_QUERY and end - begin < PAGE_SIZE):
            raise ValueError(f"Invalid OPS range {begin}-{end}")
        if self.compact:
            end = min(end, begin + 4)

        async def send() -> tuple[httpx.Response, bytes]:
            nonlocal end
            requested_range = f"{begin}-{end}"
            try:
                return await self._get(
                    SEARCH_URL,
                    {
                        "Accept": "application/exchange+xml",
                        "X-OPS-Range": requested_range,
                        **self.compact_headers,
                    },
                    params={"q": query, "Range": requested_range},
                    throttle_name="search",
                )
            except (httpx.ReadTimeout, httpx.RemoteProtocolError):
                if self.compact:
                    end = begin + max(1, (end - begin + 1) // 2) - 1
                raise

        response, body = await self._request_with_retries(send, "search")
        if response.status_code == 404 and begin == 1 and _is_no_results(body):
            return EpoPage(body, 0, 0, ())
        response.raise_for_status()
        if not body:
            raise EpoError("OPS returned an empty successful response")
        return EpoPage.parse(body, begin, end)

    async def read_images(self, path: str, headers: dict[str, str], limit: int) -> bytes:
        throttle_name = "images" if path.startswith("images/") else "retrieval"

        async def send() -> tuple[httpx.Response, bytes]:
            return await self._get(
                f"{OPS_ROOT}/{path}", headers, byte_limit=limit, throttle_name=throttle_name
            )

        response, body = await self._request_with_retries(send, throttle_name)
        response.raise_for_status()
        return body
