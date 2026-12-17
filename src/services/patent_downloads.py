from contextlib import ExitStack
from uuid import UUID, uuid4

from src.schemas.agent import PatentDownload

MAX_CACHE_BYTES = 32 * 1024 * 1024
MAX_FILES = 32


class PatentDownloads:
    """Keep recent public PDFs for this API process."""

    def __init__(self) -> None:
        self._files: dict[UUID, tuple[str, bytes]] = {}
        self._pinned: set[UUID] = set()
        self._bytes = 0

    def save(self, publication_id: str, data: bytes, pins: ExitStack) -> PatentDownload | None:
        pinned_bytes = sum(len(self._files[file_id][1]) for file_id in self._pinned)
        if pinned_bytes + len(data) > MAX_CACHE_BYTES or len(self._pinned) >= MAX_FILES:
            return None

        while self._bytes + len(data) > MAX_CACHE_BYTES or len(self._files) >= MAX_FILES:
            oldest = next(file_id for file_id in self._files if file_id not in self._pinned)
            _, old = self._files.pop(oldest)
            self._bytes -= len(old)
        file_id = uuid4()
        self._files[file_id] = (publication_id, data)
        self._bytes += len(data)
        self._pinned.add(file_id)
        pins.callback(self._pinned.remove, file_id)
        return PatentDownload(
            publication_id=publication_id, download_url=f"/api/v1/agent/downloads/{file_id}"
        )

    def get(self, file_id: UUID) -> tuple[str, bytes] | None:
        return self._files.get(file_id)
