"""Admin CLI for API keys and audit-log retention.

    kassist keys create --name "Asha (HR)" --groups hr,all-staff [--admin] [--expires-days 90]
    kassist keys list
    kassist keys rotate <key-id>      # new key, same name/groups/role; old one revoked
    kassist keys revoke <key-id>
    kassist users add asha@company.com --name "Asha" --groups hr,all-staff [--admin]
    kassist users list
    kassist users disable|enable asha@company.com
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
    create.add_argument(
        "--expires-days",
        type=int,
        default=None,
        help="days until the key stops working (default AUTH_KEY_EXPIRY_DAYS=90; 0 = never)",
    )
    ksub.add_parser("list", help="list keys (never shows the key itself)")
    rotate = ksub.add_parser("rotate", help="replace a key: prints the new one, revokes the old")
    rotate.add_argument("key_id")
    rotate.add_argument("--expires-days", type=int, default=None)
    revoke = ksub.add_parser("revoke", help="revoke a key by id")
    revoke.add_argument("key_id")

    users = sub.add_parser("users", help="people who sign in with the company account (SSO)")
    usub = users.add_subparsers(dest="users_command", required=True)
    add = usub.add_parser("add", help="add a person, or change their name/groups/role")
    add.add_argument("email")
    add.add_argument("--name", default=None)
    add.add_argument("--groups", default=None, help="comma-separated; replaces existing groups")
    role = add.add_mutually_exclusive_group()
    role.add_argument("--admin", action="store_true", help="may manage documents")
    role.add_argument("--user", action="store_true", help="remove the admin role")
    usub.add_parser("list", help="list people and their access")
    for action in ("disable", "enable"):
        cmd = usub.add_parser(action, help=f"{action} sign-in for a person")
        cmd.add_argument("email")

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
    from kassist.auth.keys import ApiKeyRecord, ApiKeyStore, Role, aware

    def expiry_days(requested: int | None, settings: Settings) -> int:
        return settings.auth.key_expiry_days if requested is None else requested

    def announce(record: ApiKeyRecord, verb: str) -> None:
        expires = aware(record.expires_at)
        until = f"expires {expires:%Y-%m-%d}" if expires else "never expires"
        print(
            f"{verb} key {record.id} for {record.name!r} "
            f"(role={record.role}, groups={','.join(record.groups)}, {until}). "
            "Store it now: it cannot be shown again.",
            file=sys.stderr,
        )

    async def run(settings: Settings, engine: AsyncEngine) -> int:
        store = ApiKeyStore(engine)
        if args.keys_command == "create":
            groups = [g for g in args.groups.split(",") if g.strip()]
            record, key = await store.create(
                args.name,
                groups,
                Role.ADMIN if args.admin else Role.USER,
                expires_in_days=expiry_days(args.expires_days, settings),
            )
            print(key)
            announce(record, "Created")
            return 0
        if args.keys_command == "rotate":
            rotated = await store.rotate(
                args.key_id, expires_in_days=expiry_days(args.expires_days, settings)
            )
            if rotated is None:
                print(f"No active key with id {args.key_id}", file=sys.stderr)
                return 1
            record, key = rotated
            print(key)
            announce(record, "Rotated: old key revoked; new")
            return 0
        if args.keys_command == "list":
            now = datetime.now(UTC)
            for r in await store.list_keys():
                expires, used = aware(r.expires_at), aware(r.last_used_at)
                if r.revoked_at:
                    state = "revoked"
                elif expires is not None and expires <= now:
                    state = "expired"
                else:
                    state = "active"
                until = f"expires {expires:%Y-%m-%d}" if expires else "never expires"
                last = f"used {used:%Y-%m-%d}" if used else "never used"
                print(
                    f"{r.id}  {r.key_prefix}...  {state:<7}  {r.role:<5}  {until:<18}  "
                    f"{last:<15}  {','.join(r.groups):<30}  {r.name}"
                )
            return 0
        if await store.revoke(args.key_id):
            print(f"Revoked {args.key_id} (other API replicas stop accepting it within 30 s).")
            return 0
        print(f"No active key with id {args.key_id}", file=sys.stderr)
        return 1

    return await _with_engine(run)


async def users(args: argparse.Namespace) -> int:
    from kassist.auth.keys import Role
    from kassist.auth.users import UserStore

    async def run(_settings: Settings, engine: AsyncEngine) -> int:
        store = UserStore(engine)
        if args.users_command == "add":
            role = Role.ADMIN if args.admin else Role.USER if args.user else None
            groups = None if args.groups is None else [g for g in args.groups.split(",")]
            record = await store.upsert(args.email, name=args.name, groups=groups, role=role)
            print(
                f"{record.email}: role={record.role}, groups={','.join(record.groups)}, "
                f"name={record.name!r}"
            )
            return 0
        if args.users_command == "list":
            for u in await store.list_users():
                state = "disabled" if u.disabled_at else "active"
                login = f"{u.last_login_at:%Y-%m-%d}" if u.last_login_at else "never"
                print(
                    f"{u.email:<40}  {state:<8}  {u.role:<5}  last sign-in {login:<10}  "
                    f"{','.join(u.groups):<30}  {u.name}"
                )
            return 0
        if await store.set_disabled(args.email, args.users_command == "disable"):
            print(f"{args.email}: sign-in {args.users_command}d.")
            return 0
        print(f"No user {args.email}", file=sys.stderr)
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
