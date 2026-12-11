from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class Patent(BaseModel):
    patent_id: str = Field(min_length=1, max_length=200)
    title: str = Field(min_length=1)
    abstract: str = Field(min_length=1)
    query: str = "artificial intelligence"
    metadata: dict[str, Any] = Field(default_factory=dict)


class TaskMessage(BaseModel):
    task_id: UUID = Field(default_factory=uuid4)
    patents: list[Patent] = Field(min_length=1, max_length=1000)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class TaskAccepted(BaseModel):
    task_id: UUID
    status: str = "PENDING"


class PatentLabel(BaseModel):
    patent_id: str
    label: str
    score: float | None = None


class TaskResult(BaseModel):
    task_id: UUID
    labels: list[PatentLabel]
    model_uri: str
    finished_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
