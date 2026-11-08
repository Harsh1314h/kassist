"""Admin CLI for API keys and audit-log retention.

    kassist keys create --name "Asha (HR)" --groups hr,all-staff [--admin]
    kassist keys list
    kassist keys revoke <key-id>
    kassist retention purge [--days 90]

`keys create` prints the key once; only its hash is stored, so it cannot be shown again.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncEngine

    from kassist.core.config import Settings

Command = Callable[["Settings", "AsyncEngine"], Awaitable[int]]


def add_parsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    keys = sub.add_parser("keys", help="manage API keys")
    ksub = keys.add_subparsers(dest="keys_command", required=True)
    create = ksub.add_parser("create", help="create a key (printed once)")
    create.add_argument("--name", required=True, help="who or what the key is for")
    create.add_argument("--groups", default="", help="comma-separated document groups")
    create.add_argument("--admin", action="store_true", help="may manage documents")
    ksub.add_parser("list", help="list keys (never shows the key itself)")
    revoke = ksub.add_parser("revoke", help="revoke a key by id")
    revoke.add_argument("key_id")

    retention = sub.add_parser("retention", help="audit-log retention")
    rsub = retention.add_subparsers(dest="retention_command", required=True)
    purge = rsub.add_parser("purge", help="delete interactions older than N days")
    purge.add_argument("--days", type=int, default=None, help="default: OBS setting (90)")


async def _with_engine(fn: Command) -> int:
    from kassist.core.config import Settings
    from kassist.knowledge.registry import DocumentRegistry

    settings = Settings()
    registry = DocumentRegistry.from_url(settings.async_postgres_dsn)
    try:
        return await fn(settings, registry.engine)
    finally:
        await registry.close()


async def keys(args: argparse.Namespace) -> int:
    from kassist.auth.keys import ApiKeyStore, Role

    async def run(_settings: Settings, engine: AsyncEngine) -> int:
        store = ApiKeyStore(engine)
        if args.keys_command == "create":
            groups = [g for g in args.groups.split(",") if g.strip()]
            record, key = await store.create(
                args.name, groups, Role.ADMIN if args.admin else Role.USER
            )
            print(key)
            print(
                f"Created key {record.id} for {record.name!r} "
                f"(role={record.role}, groups={','.join(record.groups)}). "
                "Store it now: it cannot be shown again.",
                file=sys.stderr,
            )
            return 0
        if args.keys_command == "list":
            for r in await store.list_keys():
                state = "revoked" if r.revoked_at else "active"
                print(
                    f"{r.id}  {r.key_prefix}…  {state:<7}  {r.role:<5}  "
                    f"{','.join(r.groups):<30}  {r.name}"
                )
            return 0
        if await store.revoke(args.key_id):
            print(f"Revoked {args.key_id} (other API replicas stop accepting it within 30 s).")
            return 0
        print(f"No active key with id {args.key_id}", file=sys.stderr)
        return 1

    return await _with_engine(run)


async def retention(args: argparse.Namespace) -> int:
    from kassist.observability.interactions import InteractionStore

    async def run(settings: Settings, engine: AsyncEngine) -> int:
        days = args.days or settings.observability.interaction_retention_days
        cutoff = datetime.now(UTC) - timedelta(days=days)
        interactions, feedback = await InteractionStore(engine).purge_before(cutoff)
        print(
            f"Deleted {interactions} interaction(s) and {feedback} feedback row(s) "
            f"older than {days} days ({cutoff:%Y-%m-%d})."
        )
        return 0

    return await _with_engine(run)
