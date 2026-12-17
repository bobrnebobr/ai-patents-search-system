import json
from io import BytesIO
from unittest.mock import Mock, call
from uuid import UUID

import pytest
from botocore.exceptions import ClientError
from pydantic import SecretStr

from src.clients.s3 import S3Archive, S3ResultStore
from src.config import Settings
from src.schemas import TaskResult

BUCKET = "patent-results"
XML_KEY = "raw/epo/v1/2026-01-15/query/0001-0025.xml"


def s3_error(code, operation):
    return ClientError({"Error": {"Code": code}}, operation)


@pytest.fixture
def settings():
    return Settings(
        s3_endpoint="https://objects.example.test",
        s3_access_key=SecretStr("test-access"),
        s3_secret_key=SecretStr("test-secret"),
        s3_bucket=BUCKET,
        s3_region="us-east-1",
    )


@pytest.fixture
def create_client(monkeypatch):
    factory = Mock()
    monkeypatch.setattr("src.clients.s3.boto3.client", factory)
    return factory


def test_archive_preserves_xml_and_uri(settings, create_client):
    client = create_client.return_value
    content = b"<publication />"
    response_body = BytesIO(content)
    client.get_object.return_value = {"Body": response_body}

    archive = S3Archive(settings)
    assert archive.read(XML_KEY) == content
    assert response_body.closed
    archive.write(XML_KEY, content)
    assert archive.uri(XML_KEY) == f"s3://{BUCKET}/{XML_KEY}"
    archive.close()

    args, kwargs = create_client.call_args
    assert args == ("s3",)
    assert kwargs["endpoint_url"] == "https://objects.example.test"
    assert kwargs["aws_access_key_id"] == "test-access"
    assert kwargs["aws_secret_access_key"] == "test-secret"
    assert kwargs["region_name"] == "us-east-1"
    assert kwargs["config"].s3 == {"addressing_style": "path"}
    assert client.mock_calls == [
        call.get_object(Bucket=BUCKET, Key=XML_KEY),
        call.put_object(Bucket=BUCKET, Key=XML_KEY, Body=content, ContentType="application/xml"),
        call.close(),
    ]


@pytest.mark.parametrize("code", ["404", "NoSuchKey", "NotFound"])
def test_archive_returns_none_for_missing_keys(settings, create_client, code):
    create_client.return_value.get_object.side_effect = s3_error(code, "GetObject")
    assert S3Archive(settings).read(XML_KEY) is None


@pytest.mark.parametrize("code", ["NoSuchBucket", "AccessDenied"])
def test_archive_propagates_other_errors(settings, create_client, code):
    error = s3_error(code, "GetObject")
    create_client.return_value.get_object.side_effect = error
    with pytest.raises(ClientError) as caught:
        S3Archive(settings).read(XML_KEY)
    assert caught.value is error


@pytest.mark.parametrize(
    "missing",
    [
        {"s3_endpoint": ""},
        {"s3_access_key": SecretStr("")},
        {"s3_secret_key": SecretStr("")},
        {"s3_access_key": SecretStr(""), "s3_secret_key": SecretStr("")},
    ],
)
def test_incomplete_settings_fail_before_opening_a_client(settings, create_client, missing):
    with pytest.raises(ValueError, match="S3_ENDPOINT, S3_ACCESS_KEY and S3_SECRET_KEY"):
        S3Archive(settings.model_copy(update=missing))
    create_client.assert_not_called()


def test_result_store_preserves_json_and_uri(settings, create_client):
    client = create_client.return_value
    result = TaskResult(task_id=UUID(int=1), query="патент")
    key = f"labels/{result.task_id}.json"

    result_store = S3ResultStore(settings)
    assert result_store.put(result) == f"s3://{BUCKET}/{key}"
    result_store.close()

    body = client.put_object.call_args.kwargs["Body"]
    assert isinstance(body, bytes)
    assert "патент".encode() in body
    assert json.loads(body) == result.model_dump(mode="json")
    assert client.mock_calls == [
        call.head_bucket(Bucket=BUCKET),
        call.put_object(Bucket=BUCKET, Key=key, Body=body, ContentType="application/json"),
        call.close(),
    ]


@pytest.mark.parametrize(
    ("region", "configuration"),
    [
        ("us-east-1", {}),
        ("eu-west-2", {"CreateBucketConfiguration": {"LocationConstraint": "eu-west-2"}}),
    ],
)
def test_result_store_creates_missing_bucket_in_configured_region(
    settings, create_client, region, configuration
):
    client = create_client.return_value
    client.head_bucket.side_effect = s3_error("404", "HeadBucket")

    S3ResultStore(settings.model_copy(update={"s3_region": region}))

    assert create_client.call_args.kwargs["region_name"] == region
    assert client.mock_calls == [
        call.head_bucket(Bucket=BUCKET),
        call.create_bucket(Bucket=BUCKET, **configuration),
    ]


def test_result_store_rechecks_bucket_created_by_another_worker(settings, create_client):
    client = create_client.return_value
    client.head_bucket.side_effect = [s3_error("NoSuchBucket", "HeadBucket"), {}]
    client.create_bucket.side_effect = s3_error("BucketAlreadyOwnedByYou", "CreateBucket")

    S3ResultStore(settings)

    assert client.mock_calls == [
        call.head_bucket(Bucket=BUCKET),
        call.create_bucket(Bucket=BUCKET),
        call.head_bucket(Bucket=BUCKET),
    ]


def test_result_store_propagates_bucket_access_errors(settings, create_client):
    client = create_client.return_value
    error = s3_error("AccessDenied", "HeadBucket")
    client.head_bucket.side_effect = error

    with pytest.raises(ClientError) as caught:
        S3ResultStore(settings)

    assert caught.value is error
    assert client.mock_calls == [call.head_bucket(Bucket=BUCKET), call.close()]


def test_result_store_propagates_bucket_creation_errors(settings, create_client):
    client = create_client.return_value
    client.head_bucket.side_effect = s3_error("NotFound", "HeadBucket")
    error = s3_error("BucketAlreadyExists", "CreateBucket")
    client.create_bucket.side_effect = error

    with pytest.raises(ClientError) as caught:
        S3ResultStore(settings)

    assert caught.value is error
    assert client.mock_calls == [
        call.head_bucket(Bucket=BUCKET),
        call.create_bucket(Bucket=BUCKET),
        call.close(),
    ]
