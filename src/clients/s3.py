import json

import boto3
from botocore.client import BaseClient
from botocore.config import Config
from botocore.exceptions import ClientError

from src.config import Settings
from src.schemas import TaskResult


def create_s3_client(settings: Settings) -> BaseClient:
    access_key = settings.s3_access_key.get_secret_value()
    secret_key = settings.s3_secret_key.get_secret_value()
    if not settings.s3_endpoint or not access_key or not secret_key:
        raise ValueError("S3_ENDPOINT, S3_ACCESS_KEY and S3_SECRET_KEY must be configured")
    return boto3.client(
        "s3",
        endpoint_url=settings.s3_endpoint,
        region_name=settings.s3_region,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": "path"},
            connect_timeout=10,
            read_timeout=60,
        ),
    )


class _S3Storage:
    def __init__(self, settings: Settings) -> None:
        self.bucket = settings.s3_bucket
        self.region = settings.s3_region
        self.client = create_s3_client(settings)

    def close(self) -> None:
        self.client.close()

    def uri(self, key: str) -> str:
        return f"s3://{self.bucket}/{key}"

    def _write(self, key: str, content: bytes, content_type: str) -> None:
        self.client.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=content,
            ContentType=content_type,
        )


def _error_code(error: ClientError) -> str | None:
    return error.response.get("Error", {}).get("Code")


class S3Archive(_S3Storage):
    def read(self, key: str) -> bytes | None:
        try:
            response = self.client.get_object(Bucket=self.bucket, Key=key)
        except ClientError as error:
            if _error_code(error) in {"404", "NoSuchKey", "NotFound"}:
                return None
            raise
        with response["Body"] as body:
            return body.read()

    def write(self, key: str, content: bytes) -> None:
        content_type = "application/json" if key.endswith(".json") else "application/xml"
        self._write(key, content, content_type)


class S3ResultStore(_S3Storage):
    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        try:
            self._ensure_bucket()
        except Exception:
            self.close()
            raise

    def _ensure_bucket(self) -> None:
        try:
            self.client.head_bucket(Bucket=self.bucket)
        except ClientError as error:
            if _error_code(error) not in {"404", "NoSuchBucket", "NotFound"}:
                raise
        else:
            return

        try:
            if self.region == "us-east-1":
                self.client.create_bucket(Bucket=self.bucket)
            else:
                self.client.create_bucket(
                    Bucket=self.bucket,
                    CreateBucketConfiguration={"LocationConstraint": self.region},
                )
        except ClientError as error:
            if _error_code(error) != "BucketAlreadyOwnedByYou":
                raise
            # Another worker created the bucket after our initial check.
            self.client.head_bucket(Bucket=self.bucket)

    def put(self, result: TaskResult) -> str:
        key = f"labels/{result.task_id}.json"
        body = json.dumps(result.model_dump(mode="json"), ensure_ascii=False).encode()
        self._write(key, body, "application/json")
        return self.uri(key)
