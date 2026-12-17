from dataclasses import dataclass
from typing import Any
from uuid import UUID

SPECTER_MODEL_ID = "allenai/specter3-small"
SPECTER_REVISION = "8a5075f072373099637dddf69e66e4d9c1ab5e16"
SPECTER_DIMENSION = 640
SPECTER_MAX_LENGTH = 1024
SPECTER_DOCUMENT_FORMAT = "title-abstract-v1"
SPECTER_ENCODER_VERSION = (
    f"{SPECTER_MODEL_ID}@{SPECTER_REVISION}/{SPECTER_DOCUMENT_FORMAT}/{SPECTER_MAX_LENGTH}"
)


@dataclass(frozen=True)
class IndexCollection:
    metadata: dict[str, Any]
    dimension: int | None
    cosine: bool


def specter_collection_metadata(namespace: UUID, import_status: str) -> dict[str, Any]:
    return {
        "embedding_run_id": str(namespace),
        "embedding_dimension": SPECTER_DIMENSION,
        "model_id": SPECTER_MODEL_ID,
        "model_revision": SPECTER_REVISION,
        "max_seq_length": SPECTER_MAX_LENGTH,
        "normalize_embeddings": True,
        "document_format": SPECTER_DOCUMENT_FORMAT,
        "import_status": import_status,
    }


def validate_specter_collection(collection: IndexCollection) -> UUID:
    if collection.dimension != SPECTER_DIMENSION or not collection.cosine:
        raise ValueError(
            f"SPECTER3 requires unnamed {SPECTER_DIMENSION}-dimensional cosine vectors"
        )
    try:
        namespace = UUID(collection.metadata["embedding_run_id"])
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError("SPECTER3 collection requires a valid embedding_run_id") from error
    expected = specter_collection_metadata(namespace, "UPLOADED")
    for field, value in expected.items():
        if field == "embedding_run_id":
            continue
        actual = collection.metadata.get(field)
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f"SPECTER3 collection has incompatible {field}")
    return namespace
