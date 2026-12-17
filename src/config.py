import re
from typing import Annotated, Literal, Self
from urllib.parse import urlsplit

from pydantic import AliasChoices, AnyHttpUrl, Field, SecretStr, StringConstraints, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", validate_by_name=True)

    app_version: str = "0.1.1"
    app_commit_sha: str = "local"
    database_url: str = "postgresql://postgres:postgres@localhost:5432/ai_patent_search"
    log_level: str = "INFO"

    mlserver_url: str = "http://localhost:8080"
    specter_model_name: str = "specter3-small"
    reranker_model_name: str = "ettin-reranker-32m"
    rerank_candidates: int = Field(default=30, ge=1, le=100)
    encoder_batch_size: int = Field(default=8, ge=1)
    mlserver_timeout: float = Field(default=60.0, gt=0)

    agent_llm_base_url: AnyHttpUrl | Literal[""] = ""
    agent_llm_model: str = ""
    agent_llm_api_key: SecretStr = SecretStr("")
    agent_timeout_seconds: float = Field(default=45.0, gt=0)
    agent_pdf_timeout_seconds: float = Field(default=900.0, gt=0)

    qdrant_url: str = "http://localhost"
    qdrant_port: int | None = Field(default=None, ge=1, le=65535)
    qdrant_api_key: SecretStr = SecretStr("")
    qdrant_collection: SecretStr = SecretStr("")
    specter_collection: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] = (
        "patents_specter3_small_v1"
    )
    qdrant_timeout: int = Field(default=300, gt=0)

    pipeline_enabled: bool = False
    backpressure_enabled: bool = True
    rabbitmq_url: str = "amqp://guest:guest@localhost:5672/"
    task_queue: str = "patent.tasks"
    dlq_queue: str = "patent.tasks.dlq"
    queue_max_length: int = Field(default=40, ge=1)
    worker_concurrency: int = Field(default=2, ge=1)
    worker_graceful_timeout: float = Field(default=60, gt=0)
    embedding_cache_size: int = Field(default=4096, ge=0)
    inference_threads: int = Field(default=1, ge=1)
    inference_delay_seconds: float = Field(default=1.0, ge=0)
    publish_timeout_seconds: float = Field(default=2.0, gt=0)
    retry_after_seconds: int = Field(default=2, ge=1)
    max_delivery_attempts: int = Field(default=3, ge=1)
    mlflow_tracking_uri: str = "https://mlflow.bobrnebobr.ru"
    mlflow_tracking_username: str = ""
    mlflow_tracking_password: str = ""
    ml_model_cache_dir: str | None = None
    encoder_model_uri: str = "models:/patent-bi-encoder@champion"
    classifier_model_uri: str = "models:/patent-classifier@champion"
    model_backend: Literal["local", "mlflow"] = "mlflow"
    local_encoder_path: str = "models/bge-m3"
    local_encoder_revision: str | None = None
    local_classifier_path: str = "scripts/work/head.pt"
    local_classifier_meta_path: str = "scripts/work/head_meta.json"
    s3_endpoint: str = Field("", validation_alias=AliasChoices("S3_ENDPOINT", "RUSTFS_ENDPOINT"))
    s3_access_key: SecretStr = Field(
        SecretStr(""), validation_alias=AliasChoices("S3_ACCESS_KEY", "RUSTFS_ACCESS_KEY")
    )
    s3_secret_key: SecretStr = Field(
        SecretStr(""), validation_alias=AliasChoices("S3_SECRET_KEY", "RUSTFS_SECRET_KEY")
    )
    s3_bucket: str = Field(
        "patent-results", validation_alias=AliasChoices("S3_BUCKET", "RUSTFS_BUCKET")
    )
    s3_region: str = "us-east-1"

    epo_ops_consumer_key: SecretStr = SecretStr("")
    epo_ops_consumer_secret: SecretStr = SecretStr("")
    epo_compact: bool = False
    epo_local_address: str = ""
    epo_sync_hour: int = Field(default=3, ge=0, le=23)
    epo_sync_minute: int = Field(default=15, ge=0, le=59)
    epo_sync_timezone: str = "Europe/Moscow"
    epo_publication_lag_days: int = Field(default=2, ge=1)
    epo_request_interval_seconds: float = Field(default=6, ge=6)
    epo_publish_retry_limit: int = Field(default=30, ge=1)

    @property
    def resolved_qdrant_port(self) -> int:
        url = urlsplit(self.qdrant_url)
        return url.port or self.qdrant_port or (443 if url.scheme == "https" else 6333)

    @model_validator(mode="after")
    def validate_collection_separation(self) -> Self:
        if self.specter_collection == self.qdrant_collection.get_secret_value().strip():
            raise ValueError("SPECTER_COLLECTION must differ from the legacy QDRANT_COLLECTION")
        return self

    @model_validator(mode="after")
    def validate_mlflow_aliases(self) -> Self:
        if self.model_backend == "mlflow":
            for name in ("encoder_model_uri", "classifier_model_uri"):
                uri = getattr(self, name)
                if not re.fullmatch(r"models:/[^/@\s]+@[^/@\s]+", uri):
                    raise ValueError(f"{name} must be a model alias URI (models:/name@alias)")
        return self
