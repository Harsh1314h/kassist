"""Company sign-in (SSO): users and short-lived session tokens.

How a person signs in (ADR-0014):

1. The UI sends them to the company identity provider (Microsoft Entra ID or Google
   Workspace, via OpenID Connect). The provider verifies who they are.
2. The UI — a trusted backend holding `AUTH_UI_SERVICE_TOKEN` — asks the API for a
   session for that verified email (`POST /v1/auth/session`).
3. The API looks the email up in the `users` table (or creates it with default groups
   when the email's domain is allowed), and returns a session token: `kss_` + a signed,
   expiring payload. The UI sends it as a bearer token, exactly like an API key.

Groups and role live here, managed by admins (`kassist users ...`), not in the identity
provider: the knowledge base's access rules stay in one place. A disabled user's
sessions stop working within the cache TTL, even though the token itself is still
within its lifetime.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime

from sqlalchemy import JSON, DateTime, String, select
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker
from sqlalchemy.orm import Mapped, mapped_column

from kassist.auth.keys import Principal, Role, normalise_groups
from kassist.knowledge.registry import Base

SESSION_PREFIX = "kss_"
USER_PRINCIPAL_PREFIX = "user:"


def _now() -> datetime:
    return datetime.now(UTC)


def normalise_email(email: str) -> str:
    return email.strip().lower()


class UserRecord(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(128))
    groups: Mapped[list[str]] = mapped_column(JSON, default=list)
    role: Mapped[str] = mapped_column(String(16), default=Role.USER.value)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    disabled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    def principal(self, expires_at: datetime | None = None) -> Principal:
        return Principal(
            USER_PRINCIPAL_PREFIX + self.id,
            self.name,
            normalise_groups(self.groups),
            Role(self.role),
            expires_at=expires_at,
        )


# ---------------------------------------------------------------------- session tokens


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


class SessionTokens:
    """Stateless signed tokens: `kss_<payload>.<HMAC-SHA256>`. Payload = user id + expiry.

    Stateless keeps verification free of database writes; revocation is handled by the
    user lookup that follows every verification (a disabled user fails it)."""

    def __init__(self, secret: str, ttl_s: float) -> None:
        if len(secret) < 32:
            raise ValueError("AUTH_SESSION_SECRET must be at least 32 characters")
        self._key = secret.encode()
        self._ttl = ttl_s

    def _sign(self, payload: str) -> str:
        return _b64(hmac.new(self._key, payload.encode(), hashlib.sha256).digest())

    def issue(self, user_id: str, *, now: float | None = None) -> tuple[str, datetime]:
        expires = (now if now is not None else time.time()) + self._ttl
        payload = _b64(json.dumps({"u": user_id, "e": int(expires)}).encode())
        token = f"{SESSION_PREFIX}{payload}.{self._sign(payload)}"
        return token, datetime.fromtimestamp(int(expires), UTC)

    def verify(self, token: str, *, now: float | None = None) -> tuple[str, datetime] | None:
        """(user id, expiry) for a genuine, unexpired token; otherwise None."""
        if not token.startswith(SESSION_PREFIX) or len(token) > 512:
            return None
        payload, _, signature = token[len(SESSION_PREFIX) :].partition(".")
        if not payload or not hmac.compare_digest(signature, self._sign(payload)):
            return None
        try:
            data = json.loads(_unb64(payload))
            user_id, expires = str(data["u"]), int(data["e"])
        except (ValueError, KeyError, TypeError):
            return None
        if expires <= (now if now is not None else time.time()):
            return None
        return user_id, datetime.fromtimestamp(expires, UTC)


# ---------------------------------------------------------------------- users


class SignInRefused(Exception):  # noqa: N818 - reads better at the call site
    """The email may not sign in (unknown and not auto-provisioned, or disabled)."""


class UserStore:
    def __init__(self, engine: AsyncEngine, *, cache_ttl_s: float = 30.0) -> None:
        self._engine = engine
        self._sessions = async_sessionmaker(engine, expire_on_commit=False)
        self._ready = False
        self._ttl = cache_ttl_s
        self._cache: dict[str, tuple[float, UserRecord | None]] = {}

    async def ensure_schema(self) -> None:
        if self._ready:
            return
        from kassist.db import migrate

        await migrate(self._engine)
        self._ready = True

    async def get(self, user_id: str) -> UserRecord | None:
        """Cached briefly: called on every request made with a session token."""
        cached = self._cache.get(user_id)
        if cached is not None and time.monotonic() - cached[0] < self._ttl:
            return cached[1]
        await self.ensure_schema()
        async with self._sessions() as session:
            record = await session.get(UserRecord, user_id)
        if len(self._cache) > 10_000:
            self._cache.clear()
        self._cache[user_id] = (time.monotonic(), record)
        return record

    async def get_by_email(self, email: str) -> UserRecord | None:
        await self.ensure_schema()
        async with self._sessions() as session:
            return (
                await session.execute(
                    select(UserRecord).where(UserRecord.email == normalise_email(email))
                )
            ).scalar_one_or_none()

    async def upsert(
        self,
        email: str,
        *,
        name: str | None = None,
        groups: Sequence[str] | None = None,
        role: Role | None = None,
    ) -> UserRecord:
        """Create a user, or update the given fields of an existing one."""
        await self.ensure_schema()
        address = normalise_email(email)
        async with self._sessions() as session, session.begin():
            record = (
                await session.execute(select(UserRecord).where(UserRecord.email == address))
            ).scalar_one_or_none()
            if record is None:
                record = UserRecord(
                    id=str(uuid.uuid4()),
                    email=address,
                    name=(name or address)[:128],
                    groups=list(normalise_groups(groups or [])),
                    role=(role or Role.USER).value,
                )
                session.add(record)
            else:
                if name is not None:
                    record.name = name[:128]
                if groups is not None:
                    record.groups = list(normalise_groups(groups))
                if role is not None:
                    record.role = role.value
        self._cache.pop(record.id, None)
        return record

    async def set_disabled(self, email: str, disabled: bool) -> bool:
        await self.ensure_schema()
        async with self._sessions() as session, session.begin():
            record = (
                await session.execute(
                    select(UserRecord).where(UserRecord.email == normalise_email(email))
                )
            ).scalar_one_or_none()
            if record is None:
                return False
            record.disabled_at = _now() if disabled else None
        self._cache.pop(record.id, None)
        return True

    async def list_users(self) -> list[UserRecord]:
        await self.ensure_schema()
        async with self._sessions() as session:
            rows = await session.execute(select(UserRecord).order_by(UserRecord.email))
            return list(rows.scalars().all())

    async def sign_in(
        self,
        email: str,
        name: str | None,
        *,
        allowed_domains: Sequence[str],
        auto_provision: bool,
        default_groups: Sequence[str],
    ) -> UserRecord:
        """Resolve a verified identity to a user allowed to sign in, or raise."""
        address = normalise_email(email)
        domain = address.rpartition("@")[2]
        if "@" not in address or not domain:
            raise SignInRefused("not an email address")
        domain_ok = domain in {d.strip().lower() for d in allowed_domains}
        record = await self.get_by_email(address)
        if record is None:
            # The domain list only decides who is let in *automatically*; a person an
            # admin added explicitly (a contractor, say) may sign in from any domain.
            if not (auto_provision and domain_ok):
                raise SignInRefused("no account for this email")
            record = await self.upsert(address, name=name, groups=default_groups)
        if record.disabled_at is not None:
            raise SignInRefused("account disabled")
        async with self._sessions() as session, session.begin():
            stored = await session.get(UserRecord, record.id)
            if stored is not None:
                stored.last_login_at = _now()
                if name and stored.name == stored.email:
                    stored.name = name[:128]  # first real sign-in fills in the name
        self._cache.pop(record.id, None)
        refreshed = await self.get(record.id)
        assert refreshed is not None
        return refreshed
