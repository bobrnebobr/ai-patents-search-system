from typing import Literal

from pydantic import BaseModel, Field

RelevanceLabel = Literal["not_relevant", "uncertain", "relevant"]


class PatentSearchRequest(BaseModel):
    model_config = {"str_strip_whitespace": True}

    text: str = Field(min_length=1, max_length=20000, description="Search query in English.")
    limit: int = Field(default=10, ge=1, le=100)


class PatentClassification(BaseModel):
    label: RelevanceLabel
    score: float = Field(ge=0, le=1, allow_inf_nan=False)


class PatentMatch(BaseModel):
    publication_id: str
    title: str
    abstract: str
    score: float = Field(allow_inf_nan=False, description="SPECTER3 cosine similarity.")
    rerank_score: float | None = Field(
        default=None, allow_inf_nan=False, description="Raw Ettin reranker logit."
    )
    cpc_codes: list[str] = Field(default_factory=list)
    ipc_codes: list[str] = Field(default_factory=list)
    relevance_label: RelevanceLabel | None = None
    relevance_score: float | None = Field(
        default=None,
        ge=0,
        le=1,
        allow_inf_nan=False,
        description="Legacy classifier score. English patent search returns null.",
    )


class PatentSearchResponse(BaseModel):
    patents: list[PatentMatch]
