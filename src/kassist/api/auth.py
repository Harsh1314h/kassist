"""/v1/auth/session — exchange a verified company identity for a session token.

Called only by the UI's backend after the identity provider has signed the person in.
The caller proves it is the UI with `X-Kassist-Service-Token` (AUTH_UI_SERVICE_TOKEN);
browsers never see that secret, so a person cannot mint a session for someone else.
"""

from __future__ import annotations

import hmac
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Header, HTTPException, Request, status
from pydantic import BaseModel, Field

from kassist.auth.users import SessionTokens, SignInRefused, UserStore
from kassist.core.logging import get_logger
from kassist.observability import metrics

log = get_logger(__name__)
router = APIRouter(prefix="/v1/auth", tags=["auth"])


class SessionIn(BaseModel):
    email: str = Field(min_length=3, max_length=320)
    name: str | None = Field(default=None, max_length=128)


class SessionOut(BaseModel):
    token: str
    expires_at: datetime
    name: str
    groups: list[str]
    role: str


@router.post("/session", response_model=SessionOut)
async def create_session(
    request: Request,
    body: SessionIn,
    x_kassist_service_token: Annotated[str | None, Header()] = None,
) -> SessionOut:
    settings = request.app.state.settings
    services = request.app.state.services
    sessions: SessionTokens | None = services.sessions
    users: UserStore | None = services.users
    expected = settings.auth.ui_service_token
    if not settings.auth.sso_enabled or sessions is None or users is None or expected is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Company sign-in is not enabled")
    if not x_kassist_service_token or not hmac.compare_digest(
        x_kassist_service_token.encode(), expected.get_secret_value().encode()
    ):
        metrics.AUTH_FAILURES.inc()
        log.warning("auth.session.bad_service_token")
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid service token")
    try:
        user = await users.sign_in(
            body.email,
            body.name,
            allowed_domains=settings.auth.sso_allowed_domains,
            auto_provision=settings.auth.sso_auto_provision,
            default_groups=settings.auth.sso_default_groups,
        )
    except SignInRefused as exc:
        log.info("auth.session.refused", reason=str(exc))
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            "This account may not use kassist. Ask an administrator for access.",
        ) from exc
    token, expires_at = sessions.issue(user.id)
    principal = user.principal(expires_at)
    log.info("auth.session.issued", user_id=user.id)
    return SessionOut(
        token=token,
        expires_at=expires_at,
        name=principal.name,
        groups=list(principal.groups),
        role=principal.role.value,
    )
