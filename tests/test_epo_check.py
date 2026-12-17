import sys
from unittest.mock import Mock

import httpx
import pytest

from src.config import Settings
from src.jobs import sync_epo

PUBLICATION_XML = """<world-patent-data>
  <biblio-search total-result-count="1">
    <range begin="1" end="1"/>
    <search-result>
      <exchange-document country="US" doc-number="12538899" kind="{kind}">
        <bibliographic-data>
          <invention-title lang="en">PRIVATE TITLE</invention-title>
        </bibliographic-data>
        <abstract lang="{language}"><p>PRIVATE ABSTRACT</p></abstract>
      </exchange-document>
    </search-result>
  </biblio-search>
</world-patent-data>
"""


@pytest.mark.parametrize(
    ("kind", "language", "status", "headers", "expected"),
    [
        ("B1", "en", 200, {}, "passed"),
        ("B2", "en", 200, {}, "did not find"),
        ("B1", "de", 200, {}, "did not find"),
        ("B1", "en", 403, {}, "HTTP 403"),
        ("B1", "en", 403, {"cf-mitigated": "challenge"}, "Cloudflare challenge (HTTP 403)"),
    ],
)
def test_check_uses_only_epo_client(monkeypatch, capsys, kind, language, status, headers, expected):
    settings = Settings(
        _env_file=None,
        epo_ops_consumer_key="PRIVATE KEY",
        epo_ops_consumer_secret="PRIVATE SECRET",
        epo_compact=True,
        epo_local_address="local-address",
    )
    monkeypatch.setattr(sync_epo, "Settings", lambda: settings)
    unauthorized_services = ["connect", "S3Archive", "PipelineRuntime", "EpoImporter"]
    for service in unauthorized_services:
        monkeypatch.setattr(sync_epo, service, Mock(side_effect=AssertionError(service)))
    monkeypatch.setattr(sys, "argv", ["sync_epo", "--check"])

    methods = []

    def handle(request):
        methods.append(request.method)
        assert request.headers["Accept"] == "application/json"
        if request.method == "POST":
            return httpx.Response(200, json={"access_token": "PRIVATE TOKEN"})
        assert request.url.params["q"] == "pn=US12538899"
        assert request.url.params["Range"] == "1-5"
        return httpx.Response(
            status, headers=headers, content=PUBLICATION_XML.format(kind=kind, language=language)
        )

    transport = Mock(return_value=httpx.MockTransport(handle))
    monkeypatch.setattr(sync_epo.httpx, "AsyncHTTPTransport", transport)

    if expected == "passed":
        sync_epo.main()
        result = capsys.readouterr().out
    else:
        with pytest.raises(SystemExit) as failure:
            sync_epo.main()
        result = str(failure.value.code)

    assert expected in result
    assert "PRIVATE" not in result
    assert methods == ["POST", "GET"]
    transport.assert_called_once_with(local_address="local-address")
    for service in unauthorized_services:
        getattr(sync_epo, service).assert_not_called()


@pytest.mark.parametrize("date_option", ["--from", "--to"])
def test_check_cannot_be_combined_with_dates(monkeypatch, capsys, date_option):
    monkeypatch.setattr(sys, "argv", ["sync_epo", "--check", date_option, "2026-07-14"])
    settings = Mock(side_effect=AssertionError("check CLI arguments before reading settings"))
    monkeypatch.setattr(sync_epo, "Settings", settings)

    with pytest.raises(SystemExit) as failure:
        sync_epo.main()

    assert failure.value.code == 2
    assert "--check cannot be combined with --from or --to" in capsys.readouterr().err
    settings.assert_not_called()
