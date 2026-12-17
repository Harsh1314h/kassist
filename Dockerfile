# syntax=docker/dockerfile:1
# Multi-stage: build deps with uv, ship a slim non-root runtime image.
# Every base image is multi-arch, so the same file builds on x86 laptops and on ARM
# servers (Oracle Cloud Ampere A1).

FROM python:3.12-slim AS builder
# Same uv version that wrote uv.lock, so dev, CI and image resolve identically.
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app

# Dependencies first — this layer is cached until uv.lock changes.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-dev


FROM python:3.12-slim AS runtime
# Security fixes Debian has released since the base image was published (openssl, libc...).
RUN apt-get update && apt-get upgrade -y --no-install-recommends && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 1000 app \
 && mkdir -p /models /var/lib/kassist/uploads \
 && chown -R app:app /models /var/lib/kassist
WORKDIR /app
COPY --from=builder --chown=app:app /app /app
# Uploaded originals live on a volume at INGEST_UPLOAD_DIR (durable ingestion queue).
# Model downloads (and Hugging Face's own cache/lock files) go to the /models volume, so
# the container can run with a read-only filesystem and models survive rebuilds.
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 \
    INGEST_UPLOAD_DIR=/var/lib/kassist/uploads EMBED_CACHE_DIR=/models \
    HF_HOME=/models/huggingface \
    ORT_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/live')"
# Behind Caddy: trust X-Forwarded-* so generated links say https. Only Caddy can reach
# this port (it is not published), so trusting any forwarder is safe here.
CMD ["uvicorn", "kassist.api.main:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8000", \
     "--proxy-headers", "--forwarded-allow-ips", "*"]
