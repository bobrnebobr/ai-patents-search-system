import json

import boto3
from botocore.exceptions import ClientError

from src.config import Settings
from src.pipeline.schemas import TaskResult


class RustFSResultStore:
    def __init__(self, settings: Settings) -> None:
        self.bucket = settings.rustfs_bucket
        self.client = boto3.client(
            "s3",
            endpoint_url=settings.rustfs_endpoint,
            aws_access_key_id=settings.rustfs_access_key,
            aws_secret_access_key=settings.rustfs_secret_key,
        )
        try:
            self.client.head_bucket(Bucket=self.bucket)
        except ClientError as error:
            code = error.response.get("Error", {}).get("Code")
            if code not in {"404", "NoSuchBucket", "NotFound"}:
                raise
            self.client.create_bucket(Bucket=self.bucket)

    def put(self, result: TaskResult) -> str:
        key = f"labels/{result.task_id}.json"
        body = json.dumps(result.model_dump(mode="json"), ensure_ascii=False).encode()
        self.client.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=body,
            ContentType="application/json",
        )
        return f"s3://{self.bucket}/{key}"
