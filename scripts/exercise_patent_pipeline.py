"""Generate synthetic patents and exercise task submission, retries, and backpressure."""

import argparse
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx

TASKS_ROUTE = "/api/v1/tasks"
QUERY = "battery pack cooling"


def emit(value: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(value, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def patent(publication_id: str) -> dict[str, str]:
    return {
        "patent_id": publication_id,
        "title": "Battery cooling system",
        "abstract": f"Liquid cooling for an electric battery pack. Record {publication_id}.",
        "query": QUERY,
    }


def generate(path: Path, count: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    batch = uuid4().hex[:8]
    with path.open("x", encoding="utf-8") as output:
        for index in range(1, count + 1):
            output.write(json.dumps(patent(f"SYNTHETIC-{batch}-{index}")) + "\n")
    emit({"file": str(path), "records": count, "batch": batch})


async def submit(client: httpx.AsyncClient, publication_id: str) -> httpx.Response:
    return await client.post(
        TASKS_ROUTE,
        headers={"Idempotency-Key": uuid4().hex},
        json={
            "task_type": "CLASSIFY_PATENTS",
            "query": QUERY,
            "patents": [patent(publication_id)],
        },
    )


async def await_result(
    client: httpx.AsyncClient, publication_id: str, timeout_seconds: float
) -> tuple[str, dict[str, Any]]:
    response = await submit(client, publication_id)
    if response.status_code != 202:
        raise RuntimeError(f"Expected HTTP 202 from task submission, got {response.status_code}")
    task_id = response.json()["task_id"]
    emit({"task_id": task_id, "status": "ACCEPTED", "publication_id": publication_id})
    async with asyncio.timeout(timeout_seconds):
        while True:
            response = await client.get(f"{TASKS_ROUTE}/{task_id}")
            response.raise_for_status()
            state = response.json()
            if state["status"] in {"DONE", "FAILED"}:
                return task_id, state
            await asyncio.sleep(0.5)


async def smoke(client: httpx.AsyncClient, timeout_seconds: float, require_mlflow: bool) -> None:
    publication_id = f"SYNTHETIC-SMOKE-{uuid4().hex[:8]}"
    task_id, state = await await_result(client, publication_id, timeout_seconds)
    if state["status"] != "DONE":
        raise RuntimeError(f"Task {task_id} reached {state['status']}, expected DONE")
    response = await client.get(f"{TASKS_ROUTE}/{task_id}/result")
    response.raise_for_status()
    versions = response.json()["model_versions"]
    if require_mlflow and (
        not {"encoder", "classifier"} <= versions.keys()
        or any(not uri.startswith("models:/") for uri in versions.values())
        or any(not uri.rsplit("/", 1)[-1].isdecimal() for uri in versions.values())
    ):
        raise RuntimeError(f"Task {task_id} did not return resolved MLflow model versions")
    emit({"task_id": task_id, "status": "DONE", "model_versions": versions})


async def poison(client: httpx.AsyncClient, timeout_seconds: float, attempts: int) -> None:
    publication_id = f"SYNTHETIC-FAIL-{uuid4().hex[:8]}"
    task_id, state = await await_result(client, publication_id, timeout_seconds)
    if state["status"] != "FAILED" or state["attempts"] != attempts:
        raise RuntimeError(
            f"Task {task_id} reached {state['status']} in {state['attempts']} attempts, "
            f"expected FAILED in {attempts}"
        )
    emit({"task_id": task_id, "status": "FAILED", "attempts": state["attempts"]})


async def flood(client: httpx.AsyncClient, duration: float, rate: float) -> None:
    loop = asyncio.get_running_loop()
    start = loop.time()
    counts: Counter[int] = Counter()
    for index in range(max(1, int(duration * rate))):
        scheduled = start + index / rate
        if loop.time() >= start + duration:
            break
        await asyncio.sleep(max(0, scheduled - loop.time()))
        response = await submit(client, "SYNTHETIC-HTTP-LOAD")
        counts[response.status_code] += 1
    emit({"responses": dict(counts)})
    if counts[503] == 0:
        raise RuntimeError("The queue did not return any HTTP 503 responses during this run")


async def run(args: argparse.Namespace) -> None:
    async with httpx.AsyncClient(base_url=args.base_url, timeout=10) as client:
        if args.scenario == "smoke":
            await smoke(client, args.timeout, args.require_mlflow)
        elif args.scenario == "poison":
            await poison(client, args.timeout, args.attempts)
        else:
            await flood(client, args.duration, args.rate)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    subcommands = parser.add_subparsers(dest="scenario", required=True)
    generator = subcommands.add_parser("generate", help="Write a new JSONL fixture for the source")
    generator.add_argument("--output", type=Path, default=Path("data/pipeline-input/patents.jsonl"))
    generator.add_argument("--count", type=int, default=256)
    smoke_parser = subcommands.add_parser("smoke", help="Verify successful task processing")
    smoke_parser.add_argument("--timeout", type=float, default=180)
    smoke_parser.add_argument("--require-mlflow", action="store_true")
    poison_parser = subcommands.add_parser("poison", help="Verify retries and DLQ delivery")
    poison_parser.add_argument("--timeout", type=float, default=45)
    poison_parser.add_argument("--attempts", type=int, default=3)
    flood_parser = subcommands.add_parser("flood", help="Verify HTTP load shedding")
    flood_parser.add_argument("--duration", type=float, default=20)
    flood_parser.add_argument("--rate", type=float, default=12)
    args = parser.parse_args()
    for name in ("count", "timeout", "attempts", "duration", "rate"):
        if getattr(args, name, 1) <= 0:
            parser.error(f"--{name} must be positive")
    try:
        if args.scenario == "generate":
            generate(args.output, args.count)
        else:
            asyncio.run(run(args))
    except (RuntimeError, OSError, httpx.HTTPError, TimeoutError) as error:
        parser.exit(1, f"Patent pipeline check failed: {error or type(error).__name__}\n")


if __name__ == "__main__":
    main()
