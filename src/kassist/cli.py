"""Developer CLI.

kassist config              print effective settings (secrets masked)
kassist llm-check "prompt"  one round-trip through the configured LLM stack
kassist ingest PATH...      index files/folders into the knowledge base
kassist worker              process queued uploads until stopped (Ctrl+C / SIGTERM)
kassist db upgrade|current  apply database migrations / show the schema revision
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import sys
from pathlib import Path

from pydantic import ValidationError

from kassist.auth import cli as admin_cli
from kassist.core.config import Settings
from kassist.core.logging import configure_logging
from kassist.evaluation import cli as eval_cli
from kassist.generation.llm import CompletionRequest, LLMError, Message, build_llm
from kassist.ingestion.loaders import is_supported
from kassist.ingestion.service import IngestionService, SubmitOutcome
from kassist.knowledge.registry import DocumentStatus
from kassist.observability import cli as feedback_cli


def _collect(paths: list[str]) -> list[tuple[Path, str]]:
    """(file, source_name) pairs. Files inside a folder are named by their path
    relative to that folder, so re-running on the same folder updates in place."""
    found: list[tuple[Path, str]] = []
    for raw in paths:
        root = Path(raw)
        if root.is_dir():
            for file in sorted(p for p in root.rglob("*") if p.is_file() and is_supported(p.name)):
                found.append((file, file.relative_to(root).as_posix()))
        elif root.is_file():
            found.append((root, root.name))
        else:
            print(f"skip: {raw} does not exist", file=sys.stderr)
    return found


def _cli_identity() -> str:
    """Who ran `kassist ingest`, for the documents' audit trail."""
    import getpass

    try:
        user = getpass.getuser()
    except Exception:  # no login name in some containers
        user = "unknown"
    return f"cli:{user}"[:128]


async def _ingest(
    settings: Settings, paths: list[str], acl: list[str] | None, *, force: bool = False
) -> int:
    from kassist.container import build_services

    files = _collect(paths)
    if not files:
        print("No supported files found.", file=sys.stderr)
        return 1
    services = build_services(settings)
    service: IngestionService = services.ingestion
    failures = 0
    try:
        for file, source_name in files:
            result = await service.ingest(
                file.read_bytes(), source_name, acl, force=force, uploaded_by=_cli_identity()
            )
            failed = result.status is DocumentStatus.FAILED
            failures += failed
            if failed:
                detail = result.error or "failed"
            elif result.status is DocumentStatus.INDEXED:
                detail = f"{result.chunk_count} chunks ({result.duration_ms:.0f} ms)"
            elif result.status is SubmitOutcome.IN_PROGRESS:
                detail = "already queued or being processed by the worker"
            else:
                detail = "same content already indexed, skipped"  # ASCII: Windows consoles
            print(f"{result.status.value:<10} {source_name:<45} {detail}")
    finally:
        await service.store.close()
        await service.registry.close()
    print(f"\n{len(files) - failures}/{len(files)} succeeded", file=sys.stderr)
    return 1 if failures else 0


async def _worker(settings: Settings) -> int:
    import signal

    from kassist.container import build_services, build_worker
    from kassist.observability.metrics import start_metrics_server

    services = build_services(settings)
    worker = build_worker(settings, services.ingestion)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        # Windows has no add_signal_handler: Ctrl+C raises KeyboardInterrupt instead.
        with contextlib.suppress(NotImplementedError, RuntimeError):
            loop.add_signal_handler(sig, stop.set)
    if settings.ingestion.worker_metrics_port:
        start_metrics_server(settings.ingestion.worker_metrics_port)
    try:
        await worker.run(stop)
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        await services.aclose()
    return 0


async def _db(settings: Settings, action: str) -> int:
    from sqlalchemy.ext.asyncio import create_async_engine

    from kassist.db import current_revision, migrate

    engine = create_async_engine(settings.async_postgres_dsn)
    try:
        if action == "upgrade":
            await migrate(engine)
        print(f"schema revision: {await current_revision(engine)}")
    finally:
        await engine.dispose()
    return 0


async def _llm_check(settings: Settings, prompt: str) -> int:
    llm = build_llm(settings)
    try:
        response = await llm.complete(
            CompletionRequest(
                messages=(Message("user", prompt),),
                temperature=settings.llm.temperature,
                max_tokens=256,
            )
        )
    except LLMError as exc:
        print(f"FAILED ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1
    finally:
        await llm.aclose()
    print(response.text.strip())
    print(
        f"\n- {response.provider}/{response.model} | "
        f"{response.usage.input_tokens}+{response.usage.output_tokens} tokens | "
        f"{response.latency_ms:.0f} ms",
        file=sys.stderr,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kassist")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("config", help="print effective settings (secrets masked)")
    check = sub.add_parser("llm-check", help="send one prompt through the LLM stack")
    check.add_argument("prompt", nargs="?", default="Reply with exactly: pong")
    ingest = sub.add_parser("ingest", help="index files or folders into the knowledge base")
    ingest.add_argument("paths", nargs="+", help="files and/or folders (searched recursively)")
    ingest.add_argument("--acl", help="comma-separated groups allowed to read these documents")
    ingest.add_argument(
        "--force", action="store_true", help="re-index unchanged files (after parser upgrades)"
    )
    sub.add_parser("worker", help="process queued uploads until stopped")
    db = sub.add_parser("db", help="database schema migrations")
    db.add_argument("action", choices=["upgrade", "current"])
    eval_cli.add_parser(sub)
    feedback_cli.add_parser(sub)
    admin_cli.add_parsers(sub)
    args = parser.parse_args(argv)

    if args.command == "eval":
        if args.eval_command == "gate":
            return eval_cli.gate(args)
        eval_cli.apply_overrides(args.set)  # before Settings() reads the environment

    try:
        settings = Settings()
    except ValidationError as exc:
        print(f"Invalid configuration:\n{exc}", file=sys.stderr)
        return 2
    configure_logging(settings.log_level, settings.log_json)

    if args.command == "config":
        print(settings.model_dump_json(indent=2))
        return 0
    if args.command == "ingest":
        acl = [g.strip() for g in args.acl.split(",") if g.strip()] if args.acl else None
        return asyncio.run(_ingest(settings, args.paths, acl, force=args.force))
    if args.command == "worker":
        return asyncio.run(_worker(settings))
    if args.command == "db":
        return asyncio.run(_db(settings, args.action))
    if args.command == "eval":
        return asyncio.run(eval_cli.run(args))
    if args.command == "feedback":
        return asyncio.run(feedback_cli.export(args))
    if args.command == "keys":
        return asyncio.run(admin_cli.keys(args))
    if args.command == "users":
        return asyncio.run(admin_cli.users(args))
    if args.command == "retention":
        return asyncio.run(admin_cli.retention(args))
    return asyncio.run(_llm_check(settings, args.prompt))


if __name__ == "__main__":
    raise SystemExit(main())
