import gzip
from types import SimpleNamespace

import httpx
import pytest

from src.clients import epo
from src.clients.epo import MAX_RETRIES, EpoClient, EpoError

NO_RESULTS_XML = (
    b"<fault><code>SERVER.EntityNotFound</code><message>No results found</message></fault>"
)
NO_RESULTS_JSON = (
    b'{"fault":{"code":{"$":"SERVER.EntityNotFound"},"message":{"$":"No results found"}}}'
)


class BrokenBody(httpx.AsyncByteStream):
    def __init__(self, error):
        self.error = error

    async def __aiter__(self):
        yield b"partial body"
        raise self.error("Interrupted response")


@pytest.mark.asyncio
async def test_compact_reduces_range_and_keeps_throttling(monkeypatch):
    ranges = []
    sleeps = []
    monkeypatch.setattr(epo, "monotonic", lambda: 10.0)

    async def sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(epo, "asyncio", SimpleNamespace(sleep=sleep))

    def handle(request):
        assert request.headers["Accept"] == "application/json"
        assert request.headers["Accept-Encoding"] == "gzip"
        assert request.headers["Connection"] == "close"
        if request.method == "POST":
            return httpx.Response(200, json={"access_token": "fixture"})
        ranges.append(request.headers["X-OPS-Range"])
        assert request.url.params["Range"] == ranges[-1]
        if len(ranges) == 1:
            return httpx.Response(
                200,
                headers={"X-Throttling-Control": "search=yellow:3"},
                stream=BrokenBody(httpx.ReadTimeout),
            )
        if len(ranges) == 2:
            return httpx.Response(200, stream=BrokenBody(httpx.RemoteProtocolError))
        page = b"""{
            "ops:world-patent-data": {
                "ops:biblio-search": {
                    "@total-result-count": "12",
                    "ops:range": {"@begin": "7", "@end": "7"},
                    "ops:search-result": {
                        "exchange-documents": {
                            "exchange-document": {
                                "@country": "WO",
                                "@doc-number": "123",
                                "@kind": "A1"
                            }
                        }
                    }
                }
            }
        }"""
        return httpx.Response(
            200, headers={"Content-Encoding": "gzip"}, content=gzip.compress(page)
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        page = await EpoClient(http, "key", "secret", 6, compact=True).fetch("query", 7, 99)

    assert ranges == ["7-11", "7-8", "7-7"]
    assert sleeps == [0, 20, 6]
    assert (page.total, page.end) == (12, 7)
    assert page.publications[0].number == "123"


@pytest.mark.asyncio
async def test_compact_retries_respect_small_range_and_attempt_limit(monkeypatch):
    ranges = []

    async def sleep(_seconds):
        pass

    monkeypatch.setattr(epo, "asyncio", SimpleNamespace(sleep=sleep))

    def handle(request):
        if request.method == "POST":
            return httpx.Response(200, json={"access_token": "fixture"})
        ranges.append(request.headers["X-OPS-Range"])
        return httpx.Response(200, stream=BrokenBody(httpx.ReadTimeout))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        with pytest.raises(httpx.ReadTimeout):
            await EpoClient(http, "key", "secret", 6, compact=True).fetch("query", 1999, 2000)

    assert ranges == ["1999-2000", *(["1999-1999"] * (MAX_RETRIES - 1))]


@pytest.mark.asyncio
@pytest.mark.parametrize("challenge_method", ["POST", "GET"])
@pytest.mark.parametrize("compact", [False, True])
async def test_challenge_stops_before_reading_body_or_retrying(challenge_method, compact):
    methods = []

    def handle(request):
        methods.append(request.method)
        if request.method != challenge_method:
            return httpx.Response(200, json={"access_token": "fixture"})
        return httpx.Response(
            403,
            headers={"cf-mitigated": "challenge", "Retry-After": "100"},
            stream=BrokenBody(httpx.ReadTimeout),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        client = EpoClient(http, "key", "secret", 0, compact=compact)
        with pytest.raises(EpoError, match=r"Cloudflare challenge \(HTTP 403\)"):
            await client.fetch("query", 1, 100)

    assert methods == (["POST"] if challenge_method == "POST" else ["POST", "GET"])


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [NO_RESULTS_XML, NO_RESULTS_JSON])
async def test_compact_accepts_no_results_in_either_format(body):
    def handle(request):
        if request.method == "POST":
            return httpx.Response(200, json={"access_token": "fixture"})
        return httpx.Response(404, content=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        page = await EpoClient(http, "key", "secret", 0, compact=True).fetch("query", 1, 3)

    assert page.total == 0
    assert page.content == body


@pytest.mark.asyncio
async def test_xml_request_sends_the_same_range_in_url_and_header():
    def handle(request):
        if request.method == "POST":
            return httpx.Response(200, json={"access_token": "fixture"})
        assert request.headers["Accept"] == "application/exchange+xml"
        assert request.headers["X-OPS-Range"] == "1-100"
        assert request.url.params["Range"] == "1-100"
        return httpx.Response(404, content=NO_RESULTS_XML)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        await EpoClient(http, "key", "secret", 0).fetch("query", 1, 100)
