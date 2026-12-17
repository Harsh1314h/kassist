"""FastAPI dependencies: who is calling, may they do this, are they over their rate limit.

Two modes (`AUTH_MODE`):

* `api_key` (default) — `Authorization: Bearer ksk_...` or `X-API-Key: ksk_...`; the key's
  groups decide which documents retrieval may see.
* `dev` — no key; groups come from the `X-User-Groups` header and the caller is an admin.
  Convenient on a laptop, unsafe anywhere else: settings validation refuses `dev` when
  `APP_ENV=prod`, and the app logs a warning at startup.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from typing import Annotated, Any, Protocol

from fastapi import Depends, Header, HTTPException, Request, status

from kassist.auth.keys import ApiKeyStore, Principal, Role, normalise_groups
from kassist.auth.users import SESSION_PREFIX, SessionTokens, UserStore
from kassist.observability import metrics

DEV_PRINCIPAL_ID = "dev"


def _bearer(authorization: str | None) -> str | None:
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return None


async def current_principal(
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
    x_api_key: Annotated[str | None, Header()] = None,
    x_user_groups: Annotated[
        str | None,
        Header(description="Dev mode only: comma-separated groups ('public' implied)"),
    ] = None,
) -> Principal:
    settings = request.app.state.settings
    if settings.auth.mode == "dev":
        groups = (x_user_groups or "").split(",")
        return Principal(DEV_PRINCIPAL_ID, "dev", normalise_groups(groups), Role.ADMIN)

    key = _bearer(authorization) or (x_api_key or "").strip() or None
    if key is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Missing API key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    services = request.app.state.services
    if key.startswith(SESSION_PREFIX):
        principal = await _session_principal(services, key)
    else:
        store: ApiKeyStore = services.api_keys
        principal = await store.verify(key)
    if principal is None:
        metrics.AUTH_FAILURES.inc()
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Invalid or revoked API key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return principal


async def _session_principal(services: Any, token: str) -> Principal | None:
    """A company sign-in session: valid signature, not expired, user still enabled."""
    sessions: SessionTokens | None = services.sessions
    users: UserStore | None = services.users
    if sessions is None or users is None:
        return None  # SSO is off: session tokens are not accepted at all
    verified = sessions.verify(token)
    if verified is None:
        return None
    user_id, expires_at = verified
    record = await users.get(user_id)
    if record is None or record.disabled_at is not None:
        return None
    return record.principal(expires_at=expires_at)


CurrentPrincipal = Annotated[Principal, Depends(current_principal)]


async def require_admin(principal: CurrentPrincipal) -> Principal:
    if not principal.is_admin:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Admin role required")
    return principal


AdminPrincipal = Annotated[Principal, Depends(require_admin)]


class Limiter(Protocol):
    async def acheck(self, key: str) -> float | None: ...


class RateLimiter:
    """Sliding-window request limit per principal (in-process).

    One replica: exact. Several replicas: each enforces the limit separately, so the
    effective limit is N x configured — use `DatabaseRateLimiter` (the default) there.
    """

    def __init__(self, per_minute: int, window_s: float = 60.0) -> None:
        self._limit = per_minute
        self._window = window_s
        self._hits: defaultdict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> float | None:
        """Records a hit; returns seconds to wait if over the limit, else None."""
        if self._limit <= 0:
            return None
        now = time.monotonic()
        hits = self._hits[key]
        while hits and now - hits[0] >= self._window:
            hits.popleft()
        if len(hits) >= self._limit:
            return max(hits[0] + self._window - now, 0.1)
        hits.append(now)
        return None

    async def acheck(self, key: str) -> float | None:
        return self.check(key)


async def rate_limited(request: Request, principal: CurrentPrincipal) -> Principal:
    limiter: Limiter = request.app.state.rate_limiter
    wait = await limiter.acheck(principal.id)
    if wait is not None:
        metrics.RATE_LIMITED.inc()
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "Rate limit exceeded",
            headers={"Retry-After": str(int(wait) + 1)},
        )
    return principal


RateLimitedPrincipal = Annotated[Principal, Depends(rate_limited)]
