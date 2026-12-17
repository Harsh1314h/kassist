"""Company sign-in: session tokens, the session exchange and user management."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from kassist.api.main import create_app
from kassist.auth.keys import Role
from kassist.auth.users import SessionTokens, UserStore
from kassist.cli import main as cli_main
from kassist.container import Services, build_sessions
from kassist.core.config import Settings
from tests.conftest import FakeLLM
from tests.fakes import make_services

SERVICE = "s" * 40
SECRET = "k" * 40
GOOD = "Employees get 24 days of annual leave [S1]."
HANDBOOK = b"# Handbook\n\n## Leave\nEmployees get 24 days of annual leave.\n"
SALARIES = b"# Salary bands\n\nStaff Engineer salary band: INR 40-60 lakh.\n"


# ------------------------------------------------------------------ tokens


def test_session_tokens_round_trip_and_reject_tampering() -> None:
    tokens = SessionTokens(SECRET, ttl_s=3600)
    token, expires = tokens.issue("user-1", now=1_000_000)
    assert token.startswith("kss_")
    assert tokens.verify(token, now=1_000_100) == ("user-1", expires)

    payload, _, signature = token.partition(".")
    assert tokens.verify(payload + "." + signature[:-2] + "AA", now=1_000_100) is None
    assert tokens.verify(token, now=1_000_000 + 3601) is None  # expired
    assert SessionTokens("x" * 40, ttl_s=3600).verify(token, now=1_000_100) is None
    for junk in ("kss_", "kss_abc", "kss_." + signature, "ksk_" + token[4:], "kss_" + "a" * 600):
        assert tokens.verify(junk, now=1_000_100) is None


def test_session_secret_must_be_long() -> None:
    with pytest.raises(ValueError, match="32 characters"):
        SessionTokens("short", ttl_s=60)


# ------------------------------------------------------------------ settings


def test_sso_needs_its_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTH_SSO_ENABLED", "true")
    with pytest.raises(ValidationError, match="AUTH_UI_SERVICE_TOKEN"):
        Settings()


def test_auto_provision_needs_a_domain_list(monkeypatch: pytest.MonkeyPatch) -> None:
    _sso_env(monkeypatch, domains="")
    with pytest.raises(ValidationError, match="AUTH_SSO_ALLOWED_DOMAINS"):
        Settings()


# ------------------------------------------------------------------ API


def _sso_env(monkeypatch: pytest.MonkeyPatch, *, domains: str = "acme.test") -> None:
    monkeypatch.setenv("AUTH_MODE", "api_key")
    monkeypatch.setenv("AUTH_SSO_ENABLED", "true")
    monkeypatch.setenv("AUTH_UI_SERVICE_TOKEN", SERVICE)
    monkeypatch.setenv("AUTH_SESSION_SECRET", SECRET)
    monkeypatch.setenv("AUTH_SSO_ALLOWED_DOMAINS", domains)
    monkeypatch.setenv("AUTH_SSO_DEFAULT_GROUPS", "all-staff")


@pytest.fixture
def sso(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[TestClient, Services]]:
    _sso_env(monkeypatch)
    settings = Settings()
    svc = make_services(FakeLLM(GOOD))
    assert svc.api_keys is not None
    svc.users = UserStore(svc.api_keys.engine, cache_ttl_s=0)
    svc.sessions = build_sessions(settings)
    _, admin = asyncio.run(svc.api_keys.create("admin", [], Role.ADMIN))
    with TestClient(create_app(settings, services=svc, readiness_checks={})) as client:
        headers = {"Authorization": f"Bearer {admin}"}
        client.post("/v1/documents", files={"file": ("handbook.md", HANDBOOK)}, headers=headers)
        client.post(
            "/v1/documents",
            files={"file": ("salaries.md", SALARIES)},
            data={"acl_groups": "hr"},
            headers=headers,
        )
        yield client, svc


def _session(client: TestClient, email: str, token: str = SERVICE):  # type: ignore[no-untyped-def]
    return client.post(
        "/v1/auth/session",
        json={"email": email, "name": "Ravi Kumar"},
        headers={"X-Kassist-Service-Token": token},
    )


def test_first_sign_in_from_an_allowed_domain_creates_the_user(
    sso: tuple[TestClient, Services],
) -> None:
    client, _ = sso
    response = _session(client, "Ravi@ACME.test")
    assert response.status_code == 200
    body = response.json()
    assert body["groups"] == ["all-staff", "public"]
    assert body["role"] == "user"

    me = client.get("/v1/me", headers={"Authorization": f"Bearer {body['token']}"}).json()
    assert me["name"] == "Ravi Kumar"
    assert me["expires_at"] is not None


def test_session_groups_decide_what_retrieval_can_see(sso: tuple[TestClient, Services]) -> None:
    client, svc = sso
    assert svc.users is not None
    asyncio.run(svc.users.upsert("asha@acme.test", name="Asha", groups=["hr"]))
    staff = _session(client, "ravi@acme.test").json()["token"]
    hr = _session(client, "asha@acme.test").json()["token"]

    def sources(token: str) -> set[str]:
        hits = client.post(
            "/v1/search",
            json={"query": "salary band staff engineer"},
            headers={"Authorization": f"Bearer {token}"},
        ).json()["hits"]
        return {h["source_name"] for h in hits}

    assert "salaries.md" not in sources(staff)
    assert "salaries.md" in sources(hr)


def test_wrong_service_token_is_rejected(sso: tuple[TestClient, Services]) -> None:
    client, _ = sso
    assert _session(client, "ravi@acme.test", token="x" * 40).status_code == 401
    assert client.post("/v1/auth/session", json={"email": "ravi@acme.test"}).status_code == 401


def test_other_domains_need_an_admin(sso: tuple[TestClient, Services]) -> None:
    client, svc = sso
    assert _session(client, "someone@gmail.com").status_code == 403
    assert svc.users is not None
    asyncio.run(svc.users.upsert("contractor@gmail.com", groups=["all-staff"]))
    assert _session(client, "contractor@gmail.com").status_code == 200


def test_disabled_users_lose_access_immediately(sso: tuple[TestClient, Services]) -> None:
    client, svc = sso
    token = _session(client, "ravi@acme.test").json()["token"]
    headers = {"Authorization": f"Bearer {token}"}
    assert client.get("/v1/me", headers=headers).status_code == 200

    assert svc.users is not None
    asyncio.run(svc.users.set_disabled("ravi@acme.test", True))
    assert client.get("/v1/me", headers=headers).status_code == 401
    assert _session(client, "ravi@acme.test").status_code == 403


def test_session_tokens_are_refused_when_sso_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTH_MODE", "api_key")
    token, _ = SessionTokens(SECRET, ttl_s=3600).issue("user-1")
    with TestClient(
        create_app(Settings(), services=make_services(FakeLLM(GOOD)), readiness_checks={})
    ) as client:
        assert client.get("/v1/me", headers={"Authorization": f"Bearer {token}"}).status_code == 401
        assert _session(client, "ravi@acme.test").status_code == 404


# ------------------------------------------------------------------ CLI


def test_users_cli(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("POSTGRES_DSN", "sqlite+aiosqlite:///cli_users.db")
    assert cli_main(["users", "add", "Asha@Acme.test", "--name", "Asha", "--groups", "hr"]) == 0
    assert "asha@acme.test: role=user, groups=hr,public" in capsys.readouterr().out
    assert cli_main(["users", "add", "asha@acme.test", "--admin"]) == 0
    assert "role=admin, groups=hr,public" in capsys.readouterr().out

    assert cli_main(["users", "disable", "asha@acme.test"]) == 0
    capsys.readouterr()
    assert cli_main(["users", "list"]) == 0
    listing = capsys.readouterr().out
    assert "asha@acme.test" in listing
    assert "disabled" in listing
    assert cli_main(["users", "enable", "nobody@acme.test"]) == 1
