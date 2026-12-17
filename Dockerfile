# syntax=docker/dockerfile:1
FROM python:3.12-slim AS python-base

ARG APP_VERSION=0.1.0
ARG APP_COMMIT_SHA=local
ENV APP_VERSION=${APP_VERSION} \
    APP_COMMIT_SHA=${APP_COMMIT_SHA} \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH=/opt/venv/bin:$PATH

WORKDIR /app
RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid appuser --create-home appuser

FROM python-base AS dependency-builder
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
RUN --mount=type=cache,target=/root/.cache/pip pip install uv==0.13.15
COPY pyproject.toml uv.lock ./

FROM dependency-builder AS worker-dependencies
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --only-group worker

FROM dependency-builder AS importer-dependencies
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --only-group importer

FROM dependency-builder AS source-dependencies
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --only-group pipeline

FROM dependency-builder AS inference-dependencies
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --only-group inference

FROM dependency-builder AS api-dependencies
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --only-group backend

FROM python-base AS worker
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && install -d -o appuser -g appuser /var/cache/patent-radar
ENV XDG_CACHE_HOME=/var/cache/patent-radar \
    HF_HOME=/var/cache/patent-radar/huggingface \
    TORCH_HOME=/var/cache/patent-radar/torch
COPY --from=worker-dependencies /opt/venv /opt/venv
COPY src/ ./src/
USER appuser
CMD ["python", "-m", "src.worker"]

FROM python-base AS importer
COPY --from=importer-dependencies /opt/venv /opt/venv
COPY src/ ./src/
USER appuser
CMD ["python", "-m", "src.jobs.sync_epo"]

FROM python-base AS source
COPY --from=source-dependencies /opt/venv /opt/venv
COPY src/ ./src/
COPY scripts/publish_patents.py ./scripts/
USER appuser
ENTRYPOINT ["python", "-m", "scripts.publish_patents"]

FROM python-base AS inference
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
ENV PYTHONPATH=/app \
    TOKENIZERS_PARALLELISM=false
COPY --from=inference-dependencies /opt/venv /opt/venv
COPY ml/ ./ml/
COPY src/ ./src/
USER appuser
EXPOSE 8080
CMD ["mlserver", "start", "/app/ml"]

FROM python-base AS api
COPY --from=api-dependencies /opt/venv /opt/venv
COPY src/ ./src/
COPY alembic.ini ./
COPY migrations/ ./migrations/
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 --start-period=10s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3)"
CMD ["python", "-m", "src.app"]
