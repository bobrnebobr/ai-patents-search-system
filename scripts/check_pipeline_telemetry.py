"""Verify one task's telemetry through the provisioned Grafana data sources."""

import argparse
import asyncio
import json
import os
import sys
from time import time_ns
from typing import Any
from uuid import UUID

import httpx

PROXY = "/api/datasources/proxy/uid"
TASK_EVENTS = {"source.published", "rabbitmq.published", "worker.task.received"}
DLQ_DEPTH = (
    'rabbitmq_detailed_queue_messages and on (queue) max by (queue) (patent_queue_info{role="dlq"})'
)
ALERT_RULES = {"patent-queue-saturated", "patent-dlq-not-empty"}


async def task_logs(client: httpx.AsyncClient, task_id: UUID) -> list[dict[str, Any]]:
    response = await client.get(
        f"{PROXY}/pipeline-logs/loki/api/v1/query_range",
        params={
            "query": f'{{service=~".+"}} | json | task_id = "{task_id}"',
            "start": str(time_ns() - 60 * 60 * 10**9),
            "limit": 200,
        },
    )
    response.raise_for_status()
    return [
        json.loads(line)
        for stream in response.json()["data"]["result"]
        for _, line in stream["values"]
    ]


async def spans_for_trace(client: httpx.AsyncClient, trace_id: str) -> list[dict[str, Any]]:
    response = await client.get(
        f"{PROXY}/pipeline-traces/api/traces/{trace_id}",
        headers={"Accept": "application/json"},
    )
    if response.status_code == 404:
        return []
    response.raise_for_status()
    payload = response.json()
    batches = payload.get("batches", payload.get("resourceSpans", []))
    return [
        span
        for batch in batches
        for scope in batch.get("scopeSpans", [])
        for span in scope["spans"]
    ]


def verify_trace(
    spans: list[dict[str, Any]], entry: str, expected: str, attempts: int
) -> list[str]:
    names = {span["name"] for span in spans}
    entry_span = "POST /api/v1/tasks" if entry == "api" else "source.task"
    required = {entry_span, "publish", "process", "inference"}
    if expected == "done":
        required.add("db.save_result")

    pending = sorted(required - names)
    process_spans = [span for span in spans if span["name"] == "process"]
    parents = {span["spanId"] for span in process_spans}
    publish_ids = {span["spanId"] for span in spans if span["name"] == "publish"}
    if publish_ids and any(span.get("parentSpanId") not in publish_ids for span in process_spans):
        pending.append("each process span must continue the publish span")
    if not any(
        attr.get("key") == "messaging.rabbitmq.queue_wait_seconds"
        for span in process_spans
        for attr in span.get("attributes", [])
    ):
        pending.append("RabbitMQ queue wait on initial delivery")
    if parents and any(
        span.get("parentSpanId") not in parents for span in spans if span["name"] == "inference"
    ):
        pending.append("each inference span must have a process parent")
    if expected == "failed":
        if len(process_spans) < attempts:
            pending.append(f"{attempts} processing attempts")
        for span in process_spans:
            if span.get("status", {}).get("code") not in {2, "STATUS_CODE_ERROR"}:
                pending.append("ERROR status on each failed attempt")
                break
        if not any(
            event.get("name") == "worker.task.dlq"
            for span in process_spans
            for event in span.get("events", [])
        ):
            pending.append("DLQ event on terminal delivery")
    return pending


async def prometheus_query(client: httpx.AsyncClient, query: str) -> list[dict[str, Any]]:
    response = await client.get(
        f"{PROXY}/pipeline-metrics/api/v1/query",
        params={"query": query},
    )
    response.raise_for_status()
    return response.json()["data"]["result"]


async def prometheus_values(client: httpx.AsyncClient, query: str) -> list[float]:
    return [float(row["value"][1]) for row in await prometheus_query(client, query)]


async def verify_task(client: httpx.AsyncClient, args: argparse.Namespace) -> dict[str, Any]:
    expected_event = "worker.task.completed" if args.expected == "done" else "worker.task.dlq"
    pending = [expected_event]
    try:
        async with asyncio.timeout(args.timeout):
            while True:
                logs = await task_logs(client, args.task_id)
                trace_ids = {
                    entry.get("trace_id")
                    for entry in logs
                    if entry.get("event") in TASK_EVENTS | {expected_event}
                }
                events = {entry.get("event") for entry in logs}
                if expected_event in events and len(trace_ids) == 1 and None not in trace_ids:
                    trace_id = trace_ids.pop()
                    spans = await spans_for_trace(client, trace_id)
                    pending = verify_trace(spans, args.entry, args.expected, args.attempts)
                    if not pending and args.expected == "failed":
                        depth = await prometheus_values(client, DLQ_DEPTH)
                        if not any(value > 0 for value in depth):
                            pending.append("positive DLQ depth in RabbitMQ scrape")
                    if not pending:
                        return {
                            "task_id": str(args.task_id),
                            "trace_id": trace_id,
                            "events": sorted(event for event in events if event),
                            "spans": [span["name"] for span in spans],
                        }
                elif expected_event in events:
                    pending = ["one trace ID across the task logs"]
                await asyncio.sleep(2)
    except TimeoutError:
        raise RuntimeError(f"Telemetry did not match expectations: {', '.join(pending)}") from None


async def verify_dashboard(client: httpx.AsyncClient) -> None:
    (await client.get("/api/dashboards/uid/patent-pipeline")).raise_for_status()
    for uid in sorted(ALERT_RULES):
        (await client.get(f"/api/v1/provisioning/alert-rules/{uid}")).raise_for_status()
    results = await prometheus_values(client, 'up{job="rabbitmq"}')
    if not results or any(value != 1 for value in results):
        raise RuntimeError("Prometheus is not scraping RabbitMQ")


async def rates(client: httpx.AsyncClient) -> dict[str, Any]:
    source, workers = await asyncio.gather(
        prometheus_values(client, "sum(rate(patent_source_published_total[30s]))"),
        prometheus_query(
            client,
            'sum by (service_instance_id) (rate(patent_worker_tasks_total{outcome="ok"}[30s]))',
        ),
    )
    instance_rates = {
        row["metric"].get("service_instance_id", "unknown"): float(row["value"][1])
        for row in workers
    }
    return {
        "window_seconds": 30,
        "source_tasks_per_second": round(sum(source), 3),
        "worker_tasks_per_second": round(sum(instance_rates.values()), 3),
        "workers": {instance: round(value, 3) for instance, value in instance_rates.items()},
    }


async def alert_states(client: httpx.AsyncClient, wait_for: str | None, timeout: float) -> dict:
    states: dict[str, str] = {}
    try:
        async with asyncio.timeout(timeout):
            while True:
                response = await client.get("/api/prometheus/grafana/api/v1/rules")
                response.raise_for_status()
                states = {
                    rule["uid"]: rule["state"]
                    for group in response.json()["data"]["groups"]
                    for rule in group["rules"]
                    if rule.get("uid") in ALERT_RULES
                }
                if wait_for is None or states.get(wait_for) == "firing":
                    return states
                await asyncio.sleep(5)
    except TimeoutError:
        raise RuntimeError(f"Alert {wait_for} did not fire. Current states: {states}") from None


async def run(args: argparse.Namespace) -> None:
    async with httpx.AsyncClient(
        base_url=args.grafana_url,
        auth=(
            os.getenv("GRAFANA_ADMIN_USER", "admin"),
            os.getenv("GRAFANA_ADMIN_PASSWORD", "admin"),
        ),
        timeout=10,
    ) as client:
        await verify_dashboard(client)
        result = await verify_task(client, args) if args.task_id else {}
        if args.rates:
            result.update(await rates(client))
        if args.alerts or args.wait_for_alert:
            result["alerts"] = await alert_states(client, args.wait_for_alert, args.timeout)
        sys.stdout.write(json.dumps({"dashboard": "patent-pipeline", **result}) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grafana-url", default="http://127.0.0.1:3000")
    parser.add_argument("--task-id", type=UUID)
    parser.add_argument("--entry", choices=("api", "source"), default="api")
    parser.add_argument("--expected", choices=("done", "failed"), default="done")
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--rates", action="store_true", help="Snapshot source and worker rates")
    parser.add_argument("--alerts", action="store_true", help="Snapshot alert states")
    parser.add_argument("--wait-for-alert", choices=sorted(ALERT_RULES))
    args = parser.parse_args()
    if args.attempts < 1 or args.timeout <= 0:
        parser.error("--attempts and --timeout must be positive")
    try:
        asyncio.run(run(args))
    except (RuntimeError, httpx.HTTPError) as error:
        parser.exit(1, f"Pipeline telemetry check failed: {error}\n")


if __name__ == "__main__":
    main()
