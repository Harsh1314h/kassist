"""Conversations kept per signed-in identity, for the length of the browser session.

Each identity (a demo role, an API key's owner, a company account) has its own list of
conversations, so switching from User to HR and back finds each one's chat where it was
left — and one identity never sees another's questions. Kept free of Streamlit so it can
be unit-tested; the UI stores one ConversationStore in st.session_state.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from typing import Any

_TITLE_CHARS = 48


@dataclass
class Conversation:
    id: int
    messages: list[dict[str, Any]] = field(default_factory=list)
    created: float = field(default_factory=time.time)

    @property
    def title(self) -> str:
        if self.created == 0.0 and self.messages:
            return f"Earlier questions ({self.questions})"
        # Named after the first real question: "hello" or "thanks" (replies with status
        # "chat") would make a poor title.
        questions = [
            m["content"]
            for m, reply in zip(self.messages, [*self.messages[1:], {}], strict=True)
            if m["role"] == "user" and (reply.get("data") or {}).get("status") != "chat"
        ]
        first = next(iter(questions), "") or next(
            (m["content"] for m in self.messages if m["role"] == "user"), ""
        )
        if not first:
            return "New conversation"
        first = " ".join(first.split())
        return first if len(first) <= _TITLE_CHARS else first[: _TITLE_CHARS - 1] + "…"

    @property
    def questions(self) -> int:
        return sum(1 for m in self.messages if m["role"] == "user")


@dataclass
class _Identity:
    conversations: dict[int, Conversation] = field(default_factory=dict)
    active: int | None = None
    restored: bool = False


class ConversationStore:
    def __init__(self) -> None:
        self._identities: dict[str, _Identity] = {}
        self._ids = itertools.count(1)

    def _of(self, identity: str) -> _Identity:
        return self._identities.setdefault(identity, _Identity())

    def active(self, identity: str) -> Conversation:
        """The conversation shown for this identity (created on first use)."""
        state = self._of(identity)
        if state.active is None or state.active not in state.conversations:
            return self.new(identity)
        return state.conversations[state.active]

    def new(self, identity: str) -> Conversation:
        """Start a fresh conversation — or stay on the current one if it is still empty."""
        state = self._of(identity)
        current = state.conversations.get(state.active) if state.active is not None else None
        if current is not None and not current.messages:
            return current
        conversation = Conversation(id=next(self._ids))
        state.conversations[conversation.id] = conversation
        state.active = conversation.id
        return conversation

    def select(self, identity: str, conversation_id: int) -> None:
        state = self._of(identity)
        if conversation_id in state.conversations:
            state.active = conversation_id

    def delete(self, identity: str, conversation_id: int) -> None:
        state = self._of(identity)
        state.conversations.pop(conversation_id, None)
        if state.active == conversation_id:
            state.active = max(state.conversations, default=None)

    def list(self, identity: str) -> list[Conversation]:
        """This identity's conversations with at least one message, newest first."""
        state = self._of(identity)
        # Newest first by creation order (ids only grow; clock ticks can tie), with the
        # restored "earlier questions" (created == 0) last.
        return sorted(
            (c for c in state.conversations.values() if c.messages),
            key=lambda c: (c.created != 0.0, c.id),
            reverse=True,
        )

    def restore(self, identity: str, history: list[dict[str, Any]]) -> None:
        """Earlier questions from the server (newest first) as one past conversation,
        once per identity per session. The current conversation stays active."""
        state = self._of(identity)
        if state.restored:
            return
        state.restored = True
        if not history:
            return
        messages: list[dict[str, Any]] = []
        for item in reversed(history):
            messages.append({"role": "user", "content": item["question"]})
            messages.append(
                {
                    "role": "assistant",
                    "content": item["answer"],
                    "data": {
                        "status": item["status"],
                        "citations": item.get("citations", []),
                        "history": True,
                    },
                }
            )
        earlier = Conversation(id=next(self._ids), messages=messages, created=0.0)
        state.conversations[earlier.id] = earlier

    def needs_restore(self, identity: str) -> bool:
        return not self._of(identity).restored

    def is_active(self, identity: str, conversation_id: int) -> bool:
        return self._of(identity).active == conversation_id
