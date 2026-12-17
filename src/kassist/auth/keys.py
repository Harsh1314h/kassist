"""API keys.

A key is `ksk_` + 43 url-safe characters (256 random bits), shown to its owner exactly
once. Only its SHA-256 hash is stored. A slow password hash (bcrypt/argon2) protects
*guessable* secrets; a 256-bit random key cannot be guessed, so a fast hash is the right
trade-off and keeps per-request verification cheap.

Each key maps to a principal: a display name, the document groups it may read and a
role (`user` or `admin`). Groups drive retrieval access control; the role gates
document management.
"""

from __future__ import annotations

import hashlib
import secrets
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum

from sqlalchemy import JSON, DateTime, String, select
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker
from sqlalchemy.orm import Mapped, mapped_column

from kassist.knowledge.registry import Base

KEY_PREFIX = "ksk_"
PUBLIC_GROUP = "public"
_CACHE_MAX = 10_000  # verified keys held in memory; cleared wholesale if ever exceeded


class Role(StrEnum):
    USER = "user"
    ADMIN = "admin"


@dataclass(frozen=True, slots=True)
class Principal:
    id: str
    name: str
    groups: tuple[str, ...]  # always includes "public"
    role: Role

    @property
    def is_admin(self) -> bool:
        return self.role is Role.ADMIN


def normalise_groups(groups: Sequence[str]) -> tuple[str, ...]:
    return tuple(sorted({g.strip() for g in groups if g.strip()} | {PUBLIC_GROUP}))


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _now() -> datetime:
    return datetime.now(UTC)


class ApiKeyRecord(Base):
    __tablename__ = "api_keys"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    name: Mapped[str] = mapped_column(String(128))
    key_prefix: Mapped[str] = mapped_column(String(12))  # "ksk_AbCd" — to recognise a key
    key_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    groups: Mapped[list[str]] = mapped_column(JSON, default=list)
    role: Mapped[str] = mapped_column(String(16), default=Role.USER.value)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    def principal(self) -> Principal:
        return Principal(self.id, self.name, normalise_groups(self.groups), Role(self.role))


class ApiKeyStore:
    """Keys in the same database as the registry. Verified keys are cached briefly so a
    request does not cost a database round trip; revocation takes effect within
    `cache_ttl_s` (default 30 s)."""

    def __init__(self, engine: AsyncEngine, *, cache_ttl_s: float = 30.0) -> None:
        self._engine = engine
        self._sessions = async_sessionmaker(engine, expire_on_commit=False)
        self._ready = False
        self._ttl = cache_ttl_s
        self._cache: dict[str, tuple[float, Principal | None]] = {}

    async def ensure_schema(self) -> None:
        if self._ready:
            return
        from kassist.db import migrate

        await migrate(self._engine)
        self._ready = True

    async def create(
        self, name: str, groups: Sequence[str], role: Role = Role.USER
    ) -> tuple[ApiKeyRecord, str]:
        """Returns the record and the plaintext key — the only time it exists."""
        await self.ensure_schema()
        key = KEY_PREFIX + secrets.token_urlsafe(32)
        record = ApiKeyRecord(
            id=str(uuid.uuid4()),
            name=name,
            key_prefix=key[:8],
            key_hash=hash_key(key),
            groups=list(normalise_groups(groups)),
            role=role.value,
        )
        async with self._sessions() as session, session.begin():
            session.add(record)
        return record, key

    async def verify(self, key: str) -> Principal | None:
        if not key.startswith(KEY_PREFIX) or len(key) > 128:
            return None
        digest = hash_key(key)
        cached = self._cache.get(digest)
        if cached is not None and time.monotonic() - cached[0] < self._ttl:
            return cached[1]
        await self.ensure_schema()
        async with self._sessions() as session:
            record = (
                await session.execute(select(ApiKeyRecord).where(ApiKeyRecord.key_hash == digest))
            ).scalar_one_or_none()
        principal = record.principal() if record and record.revoked_at is None else None
        if principal is not None:
            # Only valid keys are cached: caching misses would let a caller spraying random
            # keys grow this dict without bound. The set of valid keys is small.
            if len(self._cache) >= _CACHE_MAX:
                self._cache.clear()
            self._cache[digest] = (time.monotonic(), principal)
        else:
            self._cache.pop(digest, None)
        return principal

    async def list_keys(self) -> list[ApiKeyRecord]:
        await self.ensure_schema()
        async with self._sessions() as session:
            rows = await session.execute(select(ApiKeyRecord).order_by(ApiKeyRecord.created_at))
            return list(rows.scalars().all())

    async def revoke(self, key_id: str) -> bool:
        await self.ensure_schema()
        async with self._sessions() as session, session.begin():
            record = await session.get(ApiKeyRecord, key_id)
            if record is None or record.revoked_at is not None:
                return False
            record.revoked_at = _now()
        self._cache.clear()  # this process forgets immediately; others within the TTL
        return True
