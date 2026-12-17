#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import Settings  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upload a dataset file to S3.")
    parser.add_argument(
        "--file",
        type=Path,
        default=Path("data/exports/epo_patents_1g.xml"),
        help="Local file to upload",
    )
    parser.add_argument(
        "--object-key",
        default="epo/epo_patents_1g.xml",
        help="Object key inside the target bucket",
    )
    return parser.parse_args()


def run_mc(arguments: list[str], environment: dict[str, str], *, capture: bool = False) -> str:
    result = subprocess.run(
        ["mc", *arguments],
        env=environment,
        check=True,
        text=True,
        stdout=subprocess.PIPE if capture else None,
    )
    return result.stdout if capture else ""


def remote_size(target: str, environment: dict[str, str]) -> int:
    output = run_mc(["stat", "--json", target], environment, capture=True)
    responses = [json.loads(line) for line in output.splitlines() if line.strip()]
    if not responses:
        raise RuntimeError(f"S3 returned no metadata for {target}")
    size = responses[-1].get("size")
    if not isinstance(size, int):
        raise RuntimeError(f"S3 metadata does not contain an integer size for {target}")
    return size


def upload(file_path: Path, object_key: str) -> str:
    if shutil.which("mc") is None:
        raise SystemExit("The MinIO-compatible 'mc' client is not installed")
    if not file_path.is_file():
        raise SystemExit(f"Dataset file does not exist: {file_path}")
    if file_path.stat().st_size == 0:
        raise SystemExit(f"Dataset file is empty: {file_path}")

    settings = Settings(_env_file=None)
    endpoint = settings.s3_endpoint
    access_key = settings.s3_access_key.get_secret_value()
    secret_key = settings.s3_secret_key.get_secret_value()
    bucket = settings.s3_bucket if "s3_bucket" in settings.model_fields_set else "datasets"
    if not all((endpoint, access_key, secret_key, bucket)):
        raise SystemExit("Set S3_ENDPOINT, S3_ACCESS_KEY, S3_SECRET_KEY and S3_BUCKET")
    normalized_key = object_key.strip("/")
    if not normalized_key:
        raise SystemExit("--object-key must not be empty")

    alias = "s3-upload"
    target = f"{alias}/{bucket}/{normalized_key}"
    with tempfile.TemporaryDirectory(prefix="s3-mc-") as config_dir:
        environment = os.environ.copy()
        environment["MC_CONFIG_DIR"] = config_dir
        run_mc(
            [
                "alias",
                "set",
                alias,
                endpoint,
                access_key,
                secret_key,
                "--api",
                "S3v4",
                "--path",
                "on",
            ],
            environment,
            capture=True,
        )
        run_mc(["mb", "--ignore-existing", f"{alias}/{bucket}"], environment, capture=True)
        run_mc(
            [
                "cp",
                "--attr",
                "Content-Type=application/xml",
                "--max-workers",
                "4",
                str(file_path),
                target,
            ],
            environment,
        )
        uploaded_size = remote_size(target, environment)

    local_size = file_path.stat().st_size
    if uploaded_size != local_size:
        raise RuntimeError(
            f"Upload size mismatch: local={local_size} bytes, S3={uploaded_size} bytes"
        )
    return f"s3://{bucket}/{normalized_key}"


def main() -> None:
    load_dotenv()
    load_dotenv(".env.rustfs")
    args = parse_args()
    destination = upload(args.file, args.object_key)
    print(f"Upload verified: {destination} ({args.file.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
