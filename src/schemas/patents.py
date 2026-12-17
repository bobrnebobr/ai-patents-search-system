import json
from datetime import date
from typing import Any

from pydantic import BaseModel, Field

PAYLOAD_FIELDS = (
    "family_id",
    "publication_authority",
    "document_number",
    "document_kind",
    "publication_date",
    "source_language",
    "cpc_codes",
    "ipc_codes",
)


class Patent(BaseModel):
    patent_id: str = Field(min_length=1, max_length=200)
    title: str = Field(min_length=1)
    abstract: str = Field(min_length=1)
    query: str = "artificial intelligence"
    metadata: dict[str, Any] = Field(default_factory=dict)


class PatentLabel(BaseModel):
    patent_id: str
    label: str
    score: float | None = Field(default=None, allow_inf_nan=False)


class PatentIndexRecord(BaseModel):
    patent: Patent
    collection: str
    content_hash: str
    encoder_version: str | None = None


def input_payload(patent: Patent) -> dict[str, Any]:
    title, abstract = patent.title.strip(), patent.abstract.strip()
    if not patent.patent_id.strip() or not title or not abstract:
        raise ValueError("Indexing requires a publication ID, title and abstract")
    payload = {
        field: patent.metadata[field] for field in PAYLOAD_FIELDS if field in patent.metadata
    }
    language = payload.get("source_language", patent.metadata.get("language", "en"))
    language_code = (
        language.strip().lower().replace("_", "-").split("-", 1)[0]
        if isinstance(language, str)
        else None
    )
    if language_code not in {"en", "eng", "english"}:
        raise ValueError("Indexing requires English patent text")
    payload["source_language"] = "en"
    for field in ("cpc_codes", "ipc_codes"):
        if field in payload and (
            not isinstance(payload[field], list)
            or any(not isinstance(code, str) for code in payload[field])
        ):
            raise ValueError(f"{field} must be a list of strings")
    published = payload.get("publication_date")
    if isinstance(published, str) and len(published) == 10:
        payload["publication_date"] = f"{date.fromisoformat(published).isoformat()}T00:00:00Z"
    return {**payload, "publication_id": patent.patent_id, "title": title, "abstract": abstract}


class InvalidIndexInput(ValueError):  # noqa: N818
    """Patent data cannot be indexed without a corrected request."""


def validate_index_patents(patents: list[Patent]) -> None:
    payloads: dict[str, str] = {}
    for patent in patents:
        try:
            payload = json.dumps(input_payload(patent), ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError) as error:
            raise InvalidIndexInput(str(error)) from error
        if payloads.setdefault(patent.patent_id, payload) != payload:
            raise InvalidIndexInput(
                "Index request contains conflicting records for one publication"
            )
