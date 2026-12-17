from io import BytesIO
from types import SimpleNamespace

import httpx
import pytest
from pypdf import PdfReader, PdfWriter

from src.clients import epo
from src.clients.epo import EpoClient
from src.clients.epo_pdf import EpoPdfClient, EpoPdfUnavailableError
from src.clients.errors import UpstreamBadResponseError


def pdf_page() -> bytes:
    data = BytesIO()
    with PdfWriter() as writer:
        writer.add_blank_page(100, 100)
        writer.write(data)
    return data.getvalue()


@pytest.mark.asyncio
async def test_public_eps_pdf() -> None:
    page_data = pdf_page()

    def reply(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "data.epo.org"
        assert request.url.path.endswith("/EP1004359NWB1/document.pdf")
        return httpx.Response(200, content=page_data)

    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as http:
        client = EpoPdfClient(http)
        assert await client.download("EP1004359B1") == page_data
        with pytest.raises(EpoPdfUnavailableError, match="OPS credentials"):
            await client.download("WO2026138695A1")
        with pytest.raises(EpoPdfUnavailableError, match="identifier"):
            await client.download("https://example.com/EP1004359B1")


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", ["", "published-data/images/"])
async def test_ops_assembles_only_exact_full_document_in_page_order(
    monkeypatch, prefix: str
) -> None:
    page_data = pdf_page()
    ranges = []
    starts = []
    now = 0.0

    async def sleep(seconds: float) -> None:
        nonlocal now
        now += seconds

    monkeypatch.setattr(epo, "monotonic", lambda: now)
    monkeypatch.setattr(epo, "asyncio", SimpleNamespace(sleep=sleep))

    def reply(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "ops.epo.org"
        if request.url.path.endswith("/auth/accesstoken"):
            return httpx.Response(200, json={"access_token": "fixture-token", "expires_in": 1200})
        starts.append(now)
        assert request.headers["authorization"] == "Bearer fixture-token"
        if request.url.path.endswith("/publication/docdb/WO.2026138695.A1/images"):
            return httpx.Response(
                200,
                text=f"""<ops:world-patent-data xmlns:ops="http://ops.epo.org">
                  <ops:document-instance system="ops.epo.org" link="WO/2026138695/A2/fullimage"
                    number-of-pages="8" desc="FullDocument"/>
                  <ops:document-instance system="ops.epo.org"
                    link="{prefix}WO/2026138695/A1/fullimage"
                    number-of-pages="2" desc="FullDocument"/>
                </ops:world-patent-data>""",
            )
        assert request.url.path.endswith("/images/WO/2026138695/A1/fullimage.pdf")
        ranges.append(request.headers["X-OPS-Range"])
        if ranges == ["1"]:
            if prefix:
                return httpx.Response(
                    429, headers={"Retry-After": "9000", "X-Throttling-Control": "images=black:0"}
                )
            return httpx.Response(429, headers={"Retry-After": "9"})
        return httpx.Response(200, content=page_data)

    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as http:
        client = EpoPdfClient(http, EpoClient(http, "key", "secret", 6))
        data = await client.download("WO2026138695A1")
    assert ranges == ["1", "1", "2"]
    assert starts == [0, 6, 15, 21]
    assert len(PdfReader(BytesIO(data)).pages) == 2


@pytest.mark.asyncio
async def test_html_response_is_not_a_pdf() -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, text="<html>error</html>"))
    async with httpx.AsyncClient(transport=transport) as http:
        with pytest.raises(UpstreamBadResponseError, match="not a complete PDF"):
            await EpoPdfClient(http).download("EP1004359B1")
