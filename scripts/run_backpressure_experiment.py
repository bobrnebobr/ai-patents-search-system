import argparse
import asyncio
import csv
import itertools
import json
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

import asyncpg
import httpx
import psutil


async def worker_memory_mib() -> float:
    total = 0.0
    for candidate in psutil.process_iter(("cmdline", "memory_info")):
        try:
            command = " ".join(candidate.info["cmdline"] or [])
            if "faststream run src.worker:app" in command:
                total += candidate.info["memory_info"].rss / 1024**2
        except psutil.Error:
            continue
    return total


async def task_metrics(database_url: str, started_at: datetime) -> tuple[int, float]:
    connection = await asyncpg.connect(database_url)
    try:
        row = await connection.fetchrow(
            """SELECT count(*) FILTER (WHERE status='DONE') AS done,
                      coalesce(avg(extract(epoch FROM finished_at-created_at))
                          FILTER (WHERE status='DONE'), 0) AS latency
               FROM pipeline_tasks
               WHERE created_at >= $1""",
            started_at,
        )
        return int(row["done"]), float(row["latency"])
    finally:
        await connection.close()


async def run(args: argparse.Namespace) -> None:
    records = [json.loads(line) for line in args.sample.read_text(encoding="utf-8").splitlines()]
    started = time.monotonic()
    started_at = datetime.now().astimezone()
    deadline = started + args.duration
    source_process = psutil.Process()
    rabbit_url = f"{args.rabbit_management}/api/queues/%2F/{quote(args.queue, safe='')}"
    counters: dict[str, int | list[float]] = {
        "accepted": 0,
        "rejected": 0,
        "latencies": [],
    }
    counters_lock = asyncio.Lock()
    fields = [
        "seconds",
        "accepted_per_second",
        "rejected_503_per_second",
        "queue_ready",
        "queue_unacked",
        "completed_total",
        "mean_task_seconds",
        "api_p95_ms",
        "source_rss_mb",
        "workers_memory_mb",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()

        async def send_load() -> None:
            async with httpx.AsyncClient(timeout=10) as client:
                for record in itertools.cycle(records):
                    before = time.monotonic()
                    response = await client.post(
                        args.url,
                        json={
                            "task_type": "CLASSIFY_PATENTS",
                            "query": record.get("query") or args.query,
                            "patents": [record],
                        },
                    )
                    latency = (time.monotonic() - before) * 1000
                    async with counters_lock:
                        if response.status_code == 202:
                            counters["accepted"] += 1
                        elif response.status_code == 503:
                            counters["rejected"] += 1
                        latencies = counters["latencies"]
                        assert isinstance(latencies, list)
                        latencies.append(latency)
                    if time.monotonic() >= deadline:
                        break

        async def sample_metrics() -> None:
            async with httpx.AsyncClient(timeout=10) as client:
                sample_number = 1
                while True:
                    sample_at = started + sample_number
                    if sample_at > deadline:
                        break
                    await asyncio.sleep(max(0, sample_at - time.monotonic()))
                    rabbit = await client.get(
                        rabbit_url, auth=(args.rabbit_user, args.rabbit_password)
                    )
                    rabbit.raise_for_status()
                    queue = rabbit.json()
                    completed, mean_task_seconds = await task_metrics(args.database_url, started_at)
                    async with counters_lock:
                        accepted = int(counters["accepted"])
                        rejected = int(counters["rejected"])
                        latencies = counters["latencies"]
                        assert isinstance(latencies, list)
                        interval_latencies = latencies.copy()
                        counters["accepted"] = 0
                        counters["rejected"] = 0
                        latencies.clear()
                    ordered = sorted(interval_latencies)
                    p95 = ordered[max(0, int(len(ordered) * 0.95) - 1)] if ordered else 0
                    writer.writerow(
                        {
                            "seconds": round(time.monotonic() - started, 2),
                            "accepted_per_second": accepted,
                            "rejected_503_per_second": rejected,
                            "queue_ready": queue.get("messages_ready", 0),
                            "queue_unacked": queue.get("messages_unacknowledged", 0),
                            "completed_total": completed,
                            "mean_task_seconds": round(mean_task_seconds, 3),
                            "api_p95_ms": round(p95, 2),
                            "source_rss_mb": round(source_process.memory_info().rss / 1024**2, 2),
                            "workers_memory_mb": round(await worker_memory_mib(), 2),
                        }
                    )
                    target.flush()
                    sample_number += 1

        await asyncio.gather(send_load(), sample_metrics())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample", type=Path, default=Path("data/experiment/patents.jsonl"))
    parser.add_argument("--url", default="http://localhost:8000/api/v1/tasks")
    parser.add_argument("--query", default="artificial intelligence")
    parser.add_argument("--duration", type=float, default=60)
    parser.add_argument("--queue", default="patent.tasks")
    parser.add_argument("--rabbit-management", default="http://localhost:15672")
    parser.add_argument("--rabbit-user", default="patent")
    parser.add_argument("--rabbit-password", default="patent")
    parser.add_argument(
        "--database-url",
        default="postgresql://postgres:postgres@localhost:5432/ai_patent_search",
    )
    asyncio.run(run(parser.parse_args()))
