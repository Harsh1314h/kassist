.DEFAULT_GOAL := help
.PHONY: help install fmt lint type test check up down api worker migrate llm-check

help:  ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

install:  ## create .venv and install git hooks
	uv sync
	uv run pre-commit install

fmt:  ## auto-format and auto-fix
	uv run ruff format .
	uv run ruff check --fix .

lint:  ## lint + format check
	uv run ruff check .
	uv run ruff format --check .

type:  ## strict type check
	uv run mypy

test:  ## unit tests with coverage
	uv run pytest --cov --cov-report=term-missing

check: lint type test  ## everything CI runs

up:  ## start Qdrant + Postgres
	docker compose up -d qdrant postgres

down:  ## stop the stack
	docker compose down

api:  ## run the API with hot reload
	uv run uvicorn kassist.api.main:app_factory --factory --reload

worker:  ## process queued uploads
	uv run kassist worker

migrate:  ## apply database migrations
	uv run kassist db upgrade

llm-check:  ## one round-trip through the configured LLM
	uv run kassist llm-check
