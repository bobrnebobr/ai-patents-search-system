from datetime import UTC, datetime
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, PrivateAttr, model_validator

from src.schemas.patents import Patent
from src.schemas.tasks import TaskType


class TaskMessage(BaseModel):
    task_id: UUID = Field(default_factory=uuid4)
    task_type: TaskType = "CLASSIFY_PATENTS"
    patents: list[Patent] = Field(min_length=1, max_length=1000)
    query: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    _publish_headers: dict[str, str] = PrivateAttr(default_factory=dict)

    def remember_publish_headers(self, headers: dict[str, str]) -> None:
        self._publish_headers = headers.copy()

    def publish_headers(self) -> dict[str, str]:
        return self._publish_headers.copy()

    @model_validator(mode="after")
    def normalize_patents(self) -> "TaskMessage":
        if self.task_type == "CLASSIFY_PATENTS" and self.query is not None:
            self.patents = [
                patent.model_copy(update={"query": self.query}) for patent in self.patents
            ]
        return self
