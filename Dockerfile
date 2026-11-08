# syntax=docker/dockerfile:1
# Multi-stage: build deps with uv, ship a slim non-root runtime image.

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
RUN useradd --create-home --uid 1000 app  && mkdir -p /models && chown app:app /models
WORKDIR /app
COPY --from=builder --chown=app:app /app /app
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/live')"
CMD ["uvicorn", "kassist.api.main:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8000"]
