import json

import pytest

from src.clients.epo import EpoError, EpoPage, LocalizedText, _is_no_results


def _page():
    document = {
        "@country": "WO",
        "@doc-number": "2026207399",
        "@kind": "A1",
        "@family-id": "101",
        "bibliographic-data": {
            "publication-reference": {
                "document-id": {
                    "@document-id-type": "epodoc",
                    "doc-number": {"$": "WO2026207399"},
                    "date": {"$": "20261001"},
                }
            },
            "invention-title": [
                {"$": "Titre", "@lang": "fr"},
                {"$": " English   title ", "@lang": "en"},
            ],
        },
        "abstract": {"@lang": "en", "p": [{"$": "First paragraph."}, {"$": "Second paragraph."}]},
    }
    return {
        "@total-result-count": "5",
        "@publications-count": "1",
        "ops:range": {"@begin": "5", "@end": "6"},
        "ops:search-result": {
            "exchange-documents": [{"exchange-document": document}],
        },
    }


def _encode(search):
    return json.dumps({"ops:world-patent-data": {"ops:biblio-search": search}}).encode()


def test_json_page_preserves_raw_content_and_publication_fields():
    body = _encode(_page())
    page = EpoPage.parse(body, 5, 6)
    assert (page.content, page.total, page.end) == (body, 5, 5)
    (patent,) = page.publications
    assert (patent.epodoc, patent.country, patent.number, patent.kind) == (
        "WO2026207399",
        "WO",
        "2026207399",
        "A1",
    )
    assert (patent.published, patent.family_id) == ("20261001", "101")
    assert patent.titles == (
        LocalizedText("fr", "Titre"),
        LocalizedText("en", "English title"),
    )
    assert patent.abstracts == (LocalizedText("en", "First paragraph. Second paragraph."),)


def test_json_can_return_a_smaller_valid_range():
    search = _page()
    search["@total-result-count"] = "100"
    search["ops:range"]["@end"] = "5"
    page = EpoPage.parse(_encode(search), 5, 25)
    assert (page.total, page.end, len(page.publications)) == (100, 5, 1)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("@total-result-count", "invalid"),
        ("@publications-count", "2"),
        ("ops:range", {"@begin": "4", "@end": "5"}),
        ("ops:search-result", {}),
    ],
)
def test_inconsistent_json_page_is_rejected(field, value):
    search = _page()
    search[field] = value
    with pytest.raises(EpoError):
        EpoPage.parse(_encode(search), 5, 6)


def test_no_results_requires_an_ops_fault():
    fault = b'{"fault":{"code":{"$":"SERVER.EntityNotFound"}}}'
    assert _is_no_results(fault)
    assert _is_no_results(b"<fault><code>SERVER.EntityNotFound</code></fault>")
    assert EpoPage.parse(fault, 1, 100).total == 0
    assert EpoPage.parse(_encode({"@total-result-count": "0"}), 1, 100).total == 0
    assert not _is_no_results(b"<html><code>SERVER.EntityNotFound</code></html>")
    assert not _is_no_results(b'{"fault":')
    assert not _is_no_results(b'{"fault":{"code":{"$":"SERVER.OtherFault"}}}')
