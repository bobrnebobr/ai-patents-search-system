from datetime import UTC, datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

from src.schemas.patents import Patent, PatentLabel, validate_index_patents

TaskType = Literal["CLASSIFY_PATENTS", "INDEX_PATENTS"]
TaskStatus = Literal["PENDING", "PROCESSING", "DONE", "FAILED"]


class TaskSubmission(BaseModel):
    task_type: TaskType
    patents: list[Patent] = Field(min_length=1, max_length=1000)
    query: str | None = Field(default=None, max_length=20_000)

    @model_validator(mode="after")
    def validate_query(self) -> "TaskSubmission":
        if self.query is not None:
            self.query = self.query.strip() or None
        if self.task_type == "CLASSIFY_PATENTS" and not self.query:
            raise ValueError("query is required for CLASSIFY_PATENTS")
        if self.task_type == "INDEX_PATENTS":
            validate_index_patents(self.patents)
        return self


class TaskAccepted(BaseModel):
    task_id: UUID
    status: TaskStatus = "PENDING"


class TaskState(TaskAccepted):
    task_type: TaskType
    attempts: int
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    result_uri: str | None
    error: str | None


class TaskMetrics(BaseModel):
    counts: dict[TaskStatus, int]
    oldest_pending_age_seconds: float | None
    average_processing_seconds: float | None
    last_successful_import_at: datetime | None


class TaskResultReference(BaseModel):
    task_id: UUID
    task_type: TaskType = "CLASSIFY_PATENTS"
    finished_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    result_uri: str | None = None


class TaskResult(TaskResultReference):
    query: str | None = None
    labels: list[PatentLabel] = Field(default_factory=list)
    indexed_ids: list[str] = Field(default_factory=list)
    model_uri: str | None = None
    model_versions: dict[str, str] = Field(default_factory=dict)
