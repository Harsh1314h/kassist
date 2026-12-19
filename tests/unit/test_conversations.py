"""Per-identity chat history in the UI (ui/conversations.py) and GET /v1/history."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ui"))
from conversations import ConversationStore


def _ask(store: ConversationStore, who: str, question: str) -> None:
    store.active(who).messages.append({"role": "user", "content": question})


def test_each_identity_keeps_its_own_conversations() -> None:
    store = ConversationStore()
    _ask(store, "User|user", "What is the hotel limit?")
    _ask(store, "HR|user", "What is the salary band for a Staff Engineer?")

    assert [c.title for c in store.list("User|user")] == ["What is the hotel limit?"]
    assert [c.title for c in store.list("HR|user")] == [
        "What is the salary band for a Staff Engineer?"
    ]
    # switching back finds the conversation where it was left
    assert store.active("User|user").messages[0]["content"] == "What is the hotel limit?"


def test_new_conversation_and_switching_between_them() -> None:
    store = ConversationStore()
    _ask(store, "u", "first question")
    first = store.active("u").id
    second = store.new("u")
    assert store.new("u") is second  # an empty conversation is reused, not duplicated
    _ask(store, "u", "second question")

    assert [c.title for c in store.list("u")] == ["second question", "first question"]
    store.select("u", first)
    assert store.active("u").messages[0]["content"] == "first question"
    assert store.is_active("u", first)


def test_long_titles_are_shortened() -> None:
    store = ConversationStore()
    _ask(store, "u", "word " * 40)
    title = store.list("u")[0].title
    assert len(title) <= 48
    assert title.endswith("…")


def test_server_history_is_restored_once_as_a_past_conversation() -> None:
    store = ConversationStore()
    history = [  # newest first, as the API returns it
        {"question": "q2", "answer": "a2", "status": "answered", "citations": []},
        {"question": "q1", "answer": "a1", "status": "refused", "citations": []},
    ]
    assert store.needs_restore("u")
    store.restore("u", history)
    assert not store.needs_restore("u")
    store.restore("u", history)  # second call does nothing
    (earlier,) = store.list("u")
    assert earlier.title == "Earlier questions (2)"
    assert [m["content"] for m in earlier.messages] == ["q1", "a1", "q2", "a2"]
    assert store.active("u").messages == []  # a fresh conversation stays active


def test_history_endpoint_returns_only_your_own_questions(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import asyncio

    from fastapi.testclient import TestClient

    from kassist.api.main import create_app
    from kassist.auth.keys import Role
    from kassist.core.config import Settings
    from tests.conftest import FakeLLM
    from tests.fakes import make_services

    monkeypatch.setenv("AUTH_MODE", "api_key")
    svc = make_services(FakeLLM("Employees get 24 days of annual leave [S1]."))
    assert svc.api_keys is not None
    _, admin = asyncio.run(svc.api_keys.create("admin", [], Role.ADMIN))
    _, ravi = asyncio.run(svc.api_keys.create("Ravi", ["all-staff"]))
    _, asha = asyncio.run(svc.api_keys.create("Asha", ["all-staff"]))
    auth = {
        n: {"Authorization": f"Bearer {k}"}
        for n, k in [("admin", admin), ("ravi", ravi), ("asha", asha)]
    }
    with TestClient(create_app(Settings(), services=svc, readiness_checks={})) as client:
        client.post(
            "/v1/documents",
            files={
                "file": (
                    "h.md",
                    b"# Handbook\n\n## Leave\nEmployees get 24 days of annual leave.\n",
                )
            },
            headers=auth["admin"],
        )
        client.post("/v1/chat", json={"question": "How many leave days?"}, headers=auth["ravi"])
        client.post("/v1/chat", json={"question": "hello"}, headers=auth["ravi"])
        client.post("/v1/chat", json={"question": "Asha's own question"}, headers=auth["asha"])
        mine = client.get("/v1/history", headers=auth["ravi"]).json()

    assert [h["question"] for h in mine] == ["hello", "How many leave days?"]  # newest first
    assert mine[0]["status"] == "chat"
    assert mine[1]["status"] == "answered"
    assert mine[1]["citations"][0]["source_name"] == "h.md"


def test_titles_skip_small_talk() -> None:
    store = ConversationStore()
    chat = store.active("u")
    chat.messages += [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "Hello!", "data": {"status": "chat"}},
        {"role": "user", "content": "When is business class allowed?"},
        {"role": "assistant", "content": "...", "data": {"status": "answered"}},
    ]
    assert chat.title == "When is business class allowed?"
    only_hello = store.new("u")
    only_hello.messages += [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "Hello!", "data": {"status": "chat"}},
    ]
    assert only_hello.title == "hello"  # nothing better to name it after
