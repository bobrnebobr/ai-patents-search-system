import os
import socket
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from time import perf_counter
from traceback import extract_tb

import psutil
from loguru import logger
from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.metrics import Meter, NoOpMeterProvider, Observation
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import OTELResourceDetector, Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import Span, SpanKind, Status, StatusCode, use_span
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from opentelemetry.util.types import Attributes

_NAME = "patent-radar"
_W3C = TraceContextTextMapPropagator()
_DEFAULT_INFERENCE_BUCKETS = (0.25, 0.5, 1, 2, 5, 10, 20, 45, 90)
_API_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10)


def resource_attributes(service: str) -> dict[str, object]:
    return {
        "service.name": os.getenv("OTEL_SERVICE_NAME") or service,
        "service.version": os.getenv("APP_VERSION", "0.1.1"),
        "service.instance.id": socket.gethostname(),
        "deployment.environment.name": "local",
        **OTELResourceDetector().detect().attributes,
    }


class PipelineMetrics:
    def __init__(
        self,
        meter: Meter,
        *,
        inference_buckets: tuple[float, ...] = _DEFAULT_INFERENCE_BUCKETS,
        slo_seconds: float = 10.0,
    ) -> None:
        self.api_requests = meter.create_counter("patent_api_requests")
        self.api_duration = meter.create_histogram(
            "patent_api_request_duration_seconds",
            unit="s",
            explicit_bucket_boundaries_advisory=_API_BUCKETS,
        )
        self.source_published = meter.create_counter("patent_source_published")
        self.source_nacks = meter.create_counter("patent_source_nacks")
        self.source_wait = meter.create_histogram(
            "patent_source_wait_seconds",
            unit="s",
            explicit_bucket_boundaries_advisory=(0.5, 1, 2, 5, 10, 20, 60),
        )
        self.worker_tasks = meter.create_counter("patent_worker_tasks")
        self.worker_inference = meter.create_histogram(
            "patent_worker_inference_duration_seconds",
            unit="s",
            explicit_bucket_boundaries_advisory=inference_buckets,
        )
        self.worker_in_progress = meter.create_up_down_counter("patent_worker_in_progress")
        self.worker_redeliveries = meter.create_counter("patent_worker_redeliveries")
        self.task_duration = meter.create_histogram(
            "patent_task_duration_seconds",
            unit="s",
            explicit_bucket_boundaries_advisory=sorted({*inference_buckets, slo_seconds, 180, 600}),
        )
        self.queue_limit = meter.create_gauge("patent_queue_limit")
        self.queue_info = meter.create_gauge("patent_queue_info")
        threshold = str(int(slo_seconds)) if slo_seconds.is_integer() else repr(slo_seconds)
        meter.create_observable_gauge(
            "patent_task_slo_info",
            callbacks=[lambda _options: (Observation(1, {"le": threshold}),)],
        )


_NOOP = PipelineMetrics(NoOpMeterProvider().get_meter(_NAME))


class Telemetry:
    def __init__(
        self,
        role: str,
        tracer_provider: TracerProvider | None = None,
        meter_provider: MeterProvider | None = None,
    ) -> None:
        self.role = role
        self.tracer_provider = tracer_provider
        self.meter_provider = meter_provider
        self.tracer = tracer_provider.get_tracer(_NAME) if tracer_provider else trace.NoOpTracer()
        self.metrics = _NOOP
        if meter_provider is not None:
            meter = meter_provider.get_meter(_NAME)
            raw_buckets = os.getenv("OTEL_INFERENCE_BUCKETS_SECONDS")
            buckets = (
                tuple(sorted({float(value) for value in raw_buckets.split(",")}))
                if raw_buckets
                else _DEFAULT_INFERENCE_BUCKETS
            )
            self.metrics = PipelineMetrics(
                meter,
                inference_buckets=buckets,
                slo_seconds=float(os.getenv("TASK_SLO_SECONDS", "10")),
            )
            process = psutil.Process()

            def read_rss(_options: object) -> tuple[Observation, ...]:
                return (Observation(process.memory_info().rss),)

            meter.create_observable_gauge(
                "patent_process_resident_memory_bytes",
                callbacks=[read_rss],
                unit="By",
            )

    def close(self) -> None:
        global _active
        if _active is self:
            _active = _DISABLED
        if self.meter_provider is not None:
            self.meter_provider.force_flush(timeout_millis=1500)
            self.meter_provider.shutdown(timeout_millis=1500)
        if self.tracer_provider is not None:
            self.tracer_provider.force_flush(timeout_millis=1500)
            self.tracer_provider.shutdown()


_DISABLED = Telemetry("")
_active = _DISABLED


def start_telemetry(service: str) -> Telemetry:
    """Configure the process once, at its entrypoint. Local runs default to disabled."""
    global _active
    if os.getenv("OTEL_SDK_DISABLED", "true").strip().lower() == "true":
        return _DISABLED

    resource = Resource.create(resource_attributes(service))
    tracer_provider = None
    meter_provider = None
    if os.getenv("OTEL_TRACES_EXPORTER", "otlp") != "none":
        tracer_provider = TracerProvider(resource=resource, shutdown_on_exit=False)
        tracer_provider.add_span_processor(
            BatchSpanProcessor(
                OTLPSpanExporter(timeout=float(os.getenv("OTEL_EXPORTER_OTLP_TIMEOUT", "1.5"))),
                max_queue_size=2048,
                max_export_batch_size=256,
            )
        )
    if os.getenv("OTEL_METRICS_EXPORTER", "otlp") != "none":
        reader = PeriodicExportingMetricReader(
            OTLPMetricExporter(timeout=float(os.getenv("OTEL_EXPORTER_OTLP_TIMEOUT", "1.5"))),
            export_interval_millis=float(os.getenv("OTEL_METRIC_EXPORT_INTERVAL", "5000")),
            export_timeout_millis=float(os.getenv("OTEL_METRIC_EXPORT_TIMEOUT", "1500")),
        )
        meter_provider = MeterProvider(
            resource=resource,
            metric_readers=[reader],
            shutdown_on_exit=False,
        )
    _active = Telemetry(service, tracer_provider, meter_provider)
    return _active


def metrics() -> PipelineMetrics:
    return _active.metrics


def register_queues(task_queue: str, dlq_queue: str, limit: int | None) -> None:
    metrics().queue_info.set(1, {"queue": task_queue, "role": "tasks"})
    metrics().queue_info.set(1, {"queue": dlq_queue, "role": "dlq"})
    if limit is not None:
        metrics().queue_limit.set(limit, {"queue": task_queue})


def record_source_nack() -> None:
    if _active.role in {"source", "scheduler", "epo-sync"}:
        metrics().source_nacks.add(1)


def trace_headers() -> dict[str, str]:
    headers: dict[str, str] = {}
    _W3C.inject(headers)
    return headers


def extract_trace(headers: Mapping[str, object]) -> Context:
    carrier = {
        key: headers[key]
        for key in ("traceparent", "tracestate")
        if isinstance(headers.get(key), str)
    }
    return _W3C.extract(carrier, context=Context())


@contextmanager
def span(
    name: str,
    *,
    kind: SpanKind = SpanKind.INTERNAL,
    attributes: Attributes = None,
    context: Context | None = None,
) -> Iterator[Span]:
    if _active.tracer_provider is None:
        # A metrics-only or stopped exporter may still propagate an existing remote trace.
        with use_span(trace.get_current_span(context), record_exception=False) as current:
            yield current
        return
    with _active.tracer.start_as_current_span(
        name,
        kind=kind,
        attributes=attributes,
        context=context,
        record_exception=False,
        set_status_on_exception=False,
    ) as current:
        try:
            yield current
        except Exception as error:
            record_error(error, target=current)
            raise


def add_event(name: str, attributes: Attributes = None) -> None:
    trace.get_current_span().add_event(name, attributes)


def safe_stack(error: BaseException) -> str:
    # Frame locations only. Neither exception text nor source lines/locals are exported.
    return "\n".join(
        f"{frame.filename}:{frame.lineno} in {frame.name}"
        for frame in extract_tb(error.__traceback__)
    )


def record_error(error: Exception, *, target: Span | None = None) -> None:
    current = target if target is not None else trace.get_current_span()
    current.set_status(Status(StatusCode.ERROR))
    if current.is_recording():
        kind = type(error).__name__
        current.record_exception(
            RuntimeError(kind),
            attributes={
                "exception.type": kind,
                "exception.message": kind,
                "exception.stacktrace": safe_stack(error),
            },
        )


@contextmanager
def inference_span(attributes: Attributes) -> Iterator[None]:
    start = perf_counter()
    try:
        with span("inference", attributes=attributes):
            yield
    finally:
        metrics().worker_inference.record(perf_counter() - start)


def log_exception(event: str, error: BaseException, **fields: object) -> None:
    logger.bind(
        event=event,
        error_type=type(error).__name__,
        stacktrace=safe_stack(error),
        **fields,
    ).error(event)
