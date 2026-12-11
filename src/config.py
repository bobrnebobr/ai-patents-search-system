from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_version: str = "0.1.1"
    app_commit_sha: str = "local"
    database_url: str = "postgresql://postgres:postgres@localhost:5432/ai_patent_search"
    log_level: str = "INFO"

    mlserver_url: str = "http://localhost:8080"
    encoder_model_name: str = "patent-bi-encoder"
    classifier_model_name: str = "patent-classifier"
    encoder_batch_size: int = Field(default=8, ge=1)
    mlserver_timeout: float = Field(default=60.0, gt=0)

    qdrant_url: str = "http://localhost"
    qdrant_port: int = Field(default=6333, ge=1, le=65535)
    qdrant_api_key: SecretStr = SecretStr("")
    qdrant_collection: SecretStr = SecretStr("")
    qdrant_timeout: int = Field(default=300, gt=0)

    pipeline_enabled: bool = False
    backpressure_enabled: bool = True
    rabbitmq_url: str = "amqp://guest:guest@localhost:5672/"
    task_queue: str = "patent.tasks"
    dlq_queue: str = "patent.tasks.dlq"
    queue_max_length: int = 40
    worker_concurrency: int = 2
    inference_threads: int = 1
    inference_delay_seconds: float = 1.0
    publish_timeout_seconds: float = 2.0
    retry_after_seconds: int = 2
    max_delivery_attempts: int = 3
    mlflow_tracking_uri: str = ""
    mlflow_tracking_username: str = ""
    mlflow_tracking_password: str = ""
    encoder_model_uri: str = "models:/patent-bi-encoder@champion"
    classifier_model_uri: str = "models:/patent-classifier@champion"
    model_backend: str = "local"
    local_encoder_path: str = "models/bge-m3"
    local_classifier_path: str = "scripts/work/head.pt"
    local_classifier_meta_path: str = "scripts/work/head_meta.json"
    rustfs_endpoint: str = ""
    rustfs_access_key: str = ""
    rustfs_secret_key: str = ""
    rustfs_bucket: str = "patent-results"
