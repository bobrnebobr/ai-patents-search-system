import argparse
import asyncio
import csv
import json
import os
import re
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote
from uuid import uuid4

import aio_pika
import asyncpg
import psutil
from testcontainers.community.postgres import PostgresContainer
from testcontainers.community.rabbitmq import RabbitMqContainer

from src.config import Settings
from src.schemas import Patent, PatentLabel, TaskResult

SUMMARY_LINE = re.compile(r"Done: published (\d+) patents with (\d+) retries")
MIB = 1024**2


class DelayedModel:
    model_uri = "experiment://fixed-delay"

    def __init__(self, settings: Settings) -> None:
        self.delay = settings.inference_delay_seconds
        self.log = Path(os.environ["PATENT_EXPERIMENT_WORKER_EVENTS"])

    def predict(self, patents: list[Patent]) -> list[PatentLabel]:
        for event in ("started", "finished"):
            if event == "finished":
                time.sleep(self.delay)
            with self.log.open("a", encoding="utf-8") as target:
                for patent in patents:
                    target.write(json.dumps([event, patent.patent_id]) + "\n")
        return [PatentLabel(patent_id=patent.patent_id, label="relevant") for patent in patents]


class StubStore:
    def __init__(self, _settings: Settings) -> None:
        pass

    def put(self, result: TaskResult) -> str:
        return f"s3://experiment/labels/{result.task_id}.json"


async def run_worker(ready: Path) -> None:
    from src.worker import build_worker

    app, _broker = build_worker(Settings(), model_factory=DelayedModel, store_factory=StubStore)

    @app.after_startup
    async def report_ready() -> None:
        ready.touch()

    await app.run()


def launch(args: list[str], env: dict[str, str], log: Path) -> subprocess.Popen[bytes]:
    with log.open("wb") as target:
        return subprocess.Popen(
            [sys.executable, "-m", *args], env=env, stdout=target, stderr=target
        )


def peak_rss(processes: list[subprocess.Popen[bytes]]) -> float:
    total = 0
    for process in processes:
        if process.poll() is None:
            try:
                total += psutil.Process(process.pid).memory_info().rss
            except psutil.NoSuchProcess:
                continue
    return round(total / MIB, 2)


def events(path: Path) -> dict[str, set[str]]:
    result: dict[str, set[str]] = {"started": set(), "finished": set()}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines(keepends=True):
            if line.endswith("\n"):
                event, patent_id = json.loads(line)
                result[event].add(patent_id)
    return result


def source_totals(path: Path) -> tuple[int, int] | None:
    output = path.read_text(encoding="utf-8")
    for line in reversed(output.splitlines()):
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(entry, dict) and entry.get("event") == "source.complete":
            return int(entry["published"]), int(entry["retries"])

    match = SUMMARY_LINE.search(output)
    if match is not None:
        return int(match[1]), int(match[2])
    return None


async def stop_processes(processes: list[subprocess.Popen[bytes]]) -> None:
    for process in processes:
        if process.poll() is None:
            process.terminate()
    for process in processes:
        try:
            await asyncio.to_thread(process.wait, 10)
        except subprocess.TimeoutExpired:
            process.kill()
            await asyncio.to_thread(process.wait)


async def live_counts(db: asyncpg.Connection, started_at: datetime) -> asyncpg.Record:
    return await db.fetchrow(
        """
        SELECT count(*) FILTER (WHERE publish_payload IS NULL) AS accepted,
               count(*) FILTER (WHERE status='PROCESSING') AS processing,
               count(*) FILTER (WHERE status='DONE') AS done,
               count(*) FILTER (WHERE status='FAILED') AS failed,
               avg(extract(epoch FROM finished_at-created_at)) FILTER (WHERE status='DONE') AS mean
        FROM pipeline_tasks WHERE created_at >= $1
        """,
        started_at,
    )


async def measure(
    name: str,
    workers: int,
    bounded: bool,
    sigterm: bool,
    args: argparse.Namespace,
    temp: Path,
    env: dict[str, str],
    writer: csv.DictWriter,
) -> dict[str, str | int | float | None]:
    queue_name = f"experiment.{uuid4().hex}"
    env = {
        **env,
        "TASK_QUEUE": queue_name,
        "DLQ_QUEUE": f"{queue_name}.dlq",
        "BACKPRESSURE_ENABLED": str(bounded),
    }
    processes = []
    workers_ready = []
    worker_logs = []
    for index in range(workers):
        path = temp / f"{name}-{index}"
        ready = path.with_suffix(".ready")
        workers_ready.append(ready)
        worker_logs.append(path.with_suffix(".log"))
        processes.append(
            launch(
                ["scripts.run_stream_backpressure", "--worker-ready", str(ready)],
                {**env, "PATENT_EXPERIMENT_WORKER_EVENTS": str(path.with_suffix(".events"))},
                worker_logs[-1],
            )
        )
    source = None
    source_log = temp / f"{name}-source.log"
    accepted_final = retries = source_seconds = 0
    ready_peak = source_peak = worker_peak = 0
    filled_at: tuple[float, int, int] | None = None
    steady_source_rate = steady_worker_rate = steady_seconds = None
    stopping = set()
    first_events = workers_ready[0].with_suffix(".events")
    try:
        async with asyncio.timeout(args.timeout):
            while not all(path.exists() for path in workers_ready):
                if any(process.poll() is not None for process in processes):
                    raise RuntimeError(f"{name}: a worker exited before readiness")
                await asyncio.sleep(0.1)

            connection = await aio_pika.connect(env["RABBITMQ_URL"])
            db = await asyncpg.connect(env["DATABASE_URL"])
            try:
                channel = await connection.channel()
                queue = await channel.get_queue(queue_name)
                started_at = datetime.now(UTC)
                started = time.monotonic()
                source = launch(["scripts.publish_patents", str(args.sample)], env, source_log)
                while True:
                    stopped = [
                        index
                        for index, process in enumerate(processes)
                        if process.poll() is not None
                    ]
                    if any(index != 0 or not stopping for index in stopped):
                        raise RuntimeError(f"{name}: a worker exited before the queue drained")
                    counts = await live_counts(db, started_at)
                    ready = (await queue.declare()).message_count
                    elapsed = time.monotonic() - started
                    source_rss = peak_rss([source])
                    worker_rss = peak_rss(processes)
                    ready_peak = max(ready_peak, ready)
                    source_peak = max(source_peak, source_rss)
                    worker_peak = max(worker_peak, worker_rss)
                    writer.writerow(
                        {
                            "mode": name,
                            "seconds": round(elapsed, 2),
                            "queue_ready": ready,
                            "source_accepted": counts["accepted"],
                            "processing": counts["processing"],
                            "completed": counts["done"],
                            "failed": counts["failed"],
                            "mean_task_seconds": round(float(counts["mean"] or 0), 3),
                            "source_rss_mib": source_rss,
                            "workers_rss_mib": worker_rss,
                        }
                    )

                    if sigterm and not stopping:
                        current = events(first_events)
                        stopping = current["started"] - current["finished"]
                        if stopping:
                            processes[0].terminate()
                    source_running = source.poll() is None
                    if source_running and filled_at is None and ready >= args.queue_limit:
                        filled_at = elapsed, counts["accepted"], counts["done"]
                    if not source_running and not source_seconds:
                        source_seconds = elapsed
                        totals = source_totals(source_log)
                        if source.returncode or totals is None:
                            raise RuntimeError(f"{name}: the JSONL source failed")
                        accepted_final, retries = totals
                        if accepted_final != args.expected_count:
                            raise RuntimeError(
                                f"{name}: the source did not publish every input record"
                            )
                        if filled_at is not None:
                            fill_time, initial_accepted, initial_done = filled_at
                            steady_seconds = round(elapsed - fill_time, 2)
                            steady_source_rate = round(
                                (accepted_final - initial_accepted) / (elapsed - fill_time), 2
                            )
                            steady_worker_rate = round(
                                (counts["done"] - initial_done) / (elapsed - fill_time), 2
                            )
                    if counts["failed"]:
                        raise RuntimeError(f"{name}: the worker failed a benchmark task")
                    if source_seconds and counts["done"] == accepted_final and ready == 0:
                        break
                    await asyncio.sleep(0.1)
            finally:
                await db.close()
                await connection.close()
    except (RuntimeError, TimeoutError):
        for path in [source_log, *worker_logs]:
            if path.exists():
                print(path.read_text(encoding="utf-8")[-3000:], file=sys.stderr)
        raise
    finally:
        await stop_processes(([source] if source else []) + processes)

    if sigterm and (
        not stopping
        or not stopping.issubset(events(first_events)["finished"])
        or processes[0].returncode
    ):
        raise RuntimeError("The SIGTERM worker did not drain its in-flight task")
    result = {
        "mode": name,
        "workers": workers,
        "accepted": accepted_final,
        "done": counts["done"],
        "retries": retries,
        "peak_ready": ready_peak,
        "configured_ready_limit": args.queue_limit if bounded else None,
        "ready_overshoot": max(0, ready_peak - args.queue_limit) if bounded else None,
        "source_seconds": round(source_seconds, 2),
        "source_patents_per_second": round(accepted_final / source_seconds, 2),
        "steady_window_seconds": steady_seconds,
        "steady_source_patents_per_second": steady_source_rate,
        "steady_worker_patents_per_second": steady_worker_rate,
        "completion_seconds": round(elapsed, 2),
        "drain_seconds": round(elapsed - source_seconds, 2),
        "mean_task_seconds": round(float(counts["mean"]), 2),
        "peak_source_rss_mib": source_peak,
        "peak_workers_rss_mib": worker_peak,
        "sigterm_drained": len(stopping),
    }
    print(json.dumps(result), flush=True)
    return result


async def compare(args: argparse.Namespace, temp: Path, env: dict[str, str]) -> None:
    configurations = {
        "unbounded-1": (1, False, False),
        "bounded-1": (1, True, False),
        "bounded-2": (2, True, False),
        "bounded-2-sigterm": (2, True, True),
    }
    fields = [
        "mode",
        "seconds",
        "queue_ready",
        "source_accepted",
        "processing",
        "completed",
        "failed",
        "mean_task_seconds",
        "source_rss_mib",
        "workers_rss_mib",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary = []
    with args.output.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for name in args.modes:
            summary.append(await measure(name, *configurations[name], args, temp, env, writer))
            output.flush()
    args.output.with_suffix(".json").write_text(
        json.dumps(
            {
                "input": args.input_description,
                "queue_limit": args.queue_limit,
                "fixed_delay_seconds": args.delay,
                "prefetch_and_worker_concurrency": 1,
                "measurements": summary,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Measure JSONL -> RabbitMQ -> FastStream with isolated PostgreSQL and RabbitMQ "
            "containers."
        )
    )
    parser.add_argument("--worker-ready", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--sample", type=Path)
    parser.add_argument("--records", type=int, default=32)
    parser.add_argument("--queue-limit", type=int, default=5)
    parser.add_argument("--delay", type=float, default=0.7)
    parser.add_argument("--timeout", type=float, default=90)
    parser.add_argument("--output", type=Path, default=Path("experiments/stream-backpressure.csv"))
    modes = ("unbounded-1", "bounded-1", "bounded-2", "bounded-2-sigterm")
    parser.add_argument("--modes", nargs="+", choices=modes, default=modes)
    args = parser.parse_args()
    if args.worker_ready:
        asyncio.run(run_worker(args.worker_ready))
        return
    if args.records < 1 or args.queue_limit < 1 or args.delay <= 0 or args.timeout <= 0:
        parser.error("record count, queue limit, delay and timeout must be positive")
    with TemporaryDirectory(prefix="patent-stream-experiment-") as directory:
        temp = Path(directory)
        if args.sample is None:
            args.expected_count = args.records
            args.input_description = f"{args.records} synthetic patent records in JSONL"
            args.sample = temp / "source.jsonl"
            with args.sample.open("w", encoding="utf-8") as target:
                for number in range(args.records):
                    target.write(
                        Patent(
                            patent_id=f"DEMO{number}",
                            title="Document classifier",
                            abstract=f"Example {number}.",
                        ).model_dump_json()
                        + "\n"
                    )
        else:
            args.input_description = f"JSONL file {args.sample.name}"
            with args.sample.open(encoding="utf-8") as source:
                args.expected_count = sum(bool(line.strip()) for line in source)
            if not args.expected_count:
                parser.error("the JSONL sample must contain at least one patent record")
        with (
            PostgresContainer("postgres:16-alpine", driver=None) as postgres,
            RabbitMqContainer("rabbitmq:4.1-management-alpine") as rabbit,
        ):
            rabbit_params = rabbit.get_connection_params()
            username = quote(rabbit_params.credentials.username, safe="")
            password = quote(rabbit_params.credentials.password, safe="")
            env = {
                **os.environ,
                "DATABASE_URL": postgres.get_connection_url(),
                "RABBITMQ_URL": f"amqp://{username}:{password}@{rabbit_params.host}:{rabbit_params.port}/",
                "QDRANT_COLLECTION": "",
                "QDRANT_URL": "http://localhost",
                "MODEL_BACKEND": "local",
                "QUEUE_MAX_LENGTH": str(args.queue_limit),
                "INFERENCE_DELAY_SECONDS": str(args.delay),
                "WORKER_CONCURRENCY": "1",
                "WORKER_GRACEFUL_TIMEOUT": "10",
                "RETRY_AFTER_SECONDS": "1",
                "LOG_LEVEL": "INFO",
                "OTEL_SDK_DISABLED": "true",
            }
            subprocess.run(
                [sys.executable, "-m", "alembic", "upgrade", "head"], env=env, check=True
            )
            asyncio.run(compare(args, temp, env))


if __name__ == "__main__":
    main()
