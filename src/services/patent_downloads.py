from uuid import UUID, uuid4

from src.schemas.agent import PatentDownload

MAX_CACHE_BYTES = 32 * 1024 * 1024
MAX_FILES = 32


class PatentDownloads:
    """Keep recent public PDFs for this API process."""

    def __init__(self) -> None:
        self._files: dict[UUID, tuple[str, bytes]] = {}
        self._bytes = 0

    def save(self, publication_id: str, data: bytes) -> PatentDownload:
        while self._files and (
            self._bytes + len(data) > MAX_CACHE_BYTES or len(self._files) >= MAX_FILES
        ):
            _, old = self._files.pop(next(iter(self._files)))
            self._bytes -= len(old)
        file_id = uuid4()
        self._files[file_id] = (publication_id, data)
        self._bytes += len(data)
        return PatentDownload(
            publication_id=publication_id, download_url=f"/api/v1/agent/downloads/{file_id}"
        )

    def get(self, file_id: UUID) -> tuple[str, bytes] | None:
        return self._files.get(file_id)
