import os

import pytest
from pydantic import SecretStr

from src.config import Settings


@pytest.fixture(autouse=True)
def clear_s3_env(monkeypatch):
    for name in os.environ:
        if name.upper().startswith(("S3_", "RUSTFS_")):
            monkeypatch.delenv(name)


def test_s3_settings_defaults():
    settings = Settings(_env_file=None)

    assert settings.s3_endpoint == ""
    assert settings.s3_bucket == "patent-results"
    assert settings.s3_region == "us-east-1"
    assert settings.s3_access_key == SecretStr("")
    assert settings.s3_secret_key == SecretStr("")


@pytest.mark.parametrize("source", ["env", "dotenv"])
def test_s3_settings_accept_legacy_variables_and_prefer_canonical_ones(
    source, monkeypatch, tmp_path
):
    legacy = {
        "RUSTFS_ENDPOINT": "https://legacy.invalid",
        "RUSTFS_BUCKET": "legacy-bucket",
        "RUSTFS_ACCESS_KEY": "legacy-key",
        "RUSTFS_SECRET_KEY": "legacy-secret",
    }
    canonical = {
        "S3_ENDPOINT": "https://storage.invalid",
        "S3_BUCKET": "s3-bucket",
        "S3_ACCESS_KEY": "s3-key",
        "S3_SECRET_KEY": "s3-secret",
        "S3_REGION": "eu-central-1",
    }

    def load(values):
        if source == "env":
            for name, value in values.items():
                monkeypatch.setenv(name, value)
            return Settings(_env_file=None)
        path = tmp_path / ".env"
        path.write_text("".join(f"{name}={value}\n" for name, value in values.items()))
        return Settings(_env_file=path)

    settings = load(legacy)
    assert settings.s3_endpoint == legacy["RUSTFS_ENDPOINT"]
    assert settings.s3_bucket == legacy["RUSTFS_BUCKET"]
    assert settings.s3_access_key == SecretStr(legacy["RUSTFS_ACCESS_KEY"])
    assert settings.s3_secret_key == SecretStr(legacy["RUSTFS_SECRET_KEY"])

    settings = load(legacy | canonical)
    assert settings.s3_endpoint == canonical["S3_ENDPOINT"]
    assert settings.s3_bucket == canonical["S3_BUCKET"]
    assert settings.s3_region == canonical["S3_REGION"]
    assert settings.s3_access_key == SecretStr(canonical["S3_ACCESS_KEY"])
    assert settings.s3_secret_key == SecretStr(canonical["S3_SECRET_KEY"])


def test_s3_settings_prefer_explicit_constructor_values(monkeypatch):
    monkeypatch.setenv("S3_ENDPOINT", "https://env.invalid")
    monkeypatch.setenv("S3_BUCKET", "env-bucket")
    monkeypatch.setenv("S3_REGION", "us-west-1")
    monkeypatch.setenv("S3_ACCESS_KEY", "env-key")
    monkeypatch.setenv("RUSTFS_SECRET_KEY", "legacy-secret")

    settings = Settings(
        _env_file=None,
        s3_endpoint="https://constructor.invalid",
        s3_bucket="constructor-bucket",
        s3_region="eu-west-1",
        s3_access_key="constructor-key",
        s3_secret_key="constructor-secret",
    )

    assert settings.s3_endpoint == "https://constructor.invalid"
    assert settings.s3_bucket == "constructor-bucket"
    assert settings.s3_region == "eu-west-1"
    assert settings.s3_access_key == SecretStr("constructor-key")
    assert settings.s3_secret_key == SecretStr("constructor-secret")
