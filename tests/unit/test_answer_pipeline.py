"""The RAG pipeline end to end: real Qdrant (in-memory) + SQLite, fake models + scripted LLM."""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest

from kassist.container import Services
from kassist.generation.answer import (
    AnswerRequest,
    AnswerStatus,
    ChatTurn,
    InvalidQuestionError,
    RefusalReason,
)
from kassist.generation.llm import LLMUnavailableError
from tests.conftest import FakeLLM
from tests.fakes import make_services

HANDBOOK = (
    b"# Handbook\n\n## Annual leave\nEmployees receive 24 days of paid annual leave per year.\n\n"
    b"## Remote work\nEmployees may work remotely up to 3 days per week.\n"
)
SALARIES = b"# Salary bands\n\n## Engineering\nSenior engineers earn between 40 and 60 lakh.\n"


async def _services(llm: FakeLLM, **kw: object) -> Services:
    svc = make_services(llm, **kw)  # type: ignore[arg-type]
    await svc.ingestion.ingest(HANDBOOK, "handbook.md")
    await svc.ingestion.ingest(SALARIES, "salaries.md", acl_groups=["hr"])
    return svc


@pytest.fixture
async def closer() -> AsyncIterator[list[Services]]:
    opened: list[Services] = []
    yield opened
    for s in opened:
        await s.aclose()


def _ask(question: str, groups: tuple[str, ...] = ("public",), **kw: object) -> AnswerRequest:
    return AnswerRequest(question=question, acl_groups=groups, **kw)  # type: ignore[arg-type]


async def test_grounded_answer_with_citations(closer: list[Services]) -> None:
    llm = FakeLLM("Employees receive 24 days of paid annual leave per year [S1].")
    svc = await _services(llm)
    closer.append(svc)

    result = await svc.answerer.answer(_ask("How many days of annual leave do employees get?"))

    assert result.status is AnswerStatus.ANSWERED
    assert result.grounded
    assert result.grounding_score == 1.0
    assert [c.label for c in result.citations] == ["S1"]
    assert result.citations[0].source_name == "handbook.md"
    assert result.citations[0].heading_path == ("Handbook", "Annual leave")
    assert result.citations[0].text.startswith("Employees receive 24 days")  # full chunk
    assert result.prompt_version == "answer_v1"
    assert result.attempts == 1
    assert result.input_tokens > 0
    # The prompt really contained the retrieved, labelled source.
    user_msg = llm.calls[0].messages[1].content
    assert "[S1] Handbook > Annual leave" in user_msg


async def test_irrelevant_question_is_refused_without_calling_the_llm(
    closer: list[Services],
) -> None:
    llm = FakeLLM("should not be called")
    svc = await _services(llm)
    closer.append(svc)

    result = await svc.answerer.answer(_ask("Capital of France?"))

    assert result.status is AnswerStatus.REFUSED
    assert result.refusal_reason is RefusalReason.NO_RELEVANT_DOCUMENTS
    assert llm.calls == []  # zero tokens spent
    assert result.input_tokens == 0


async def test_acl_hides_restricted_documents(closer: list[Services]) -> None:
    llm = FakeLLM("Senior engineers earn between 40 and 60 lakh [S1].")
    svc = await _services(llm)
    closer.append(svc)
    question = "How much do senior engineers earn in salary bands?"

    public = await svc.answerer.answer(_ask(question))
    hr = await svc.answerer.answer(_ask(question, groups=("public", "hr")))

    assert all(c.source_name != "salaries.md" for c in public.citations)
    assert hr.status is AnswerStatus.ANSWERED
    assert hr.citations[0].source_name == "salaries.md"


async def test_model_no_answer_becomes_refusal(closer: list[Services]) -> None:
    svc = await _services(FakeLLM("NO_ANSWER"))
    closer.append(svc)

    result = await svc.answerer.answer(_ask("Is remote work allowed from another country?"))

    assert result.status is AnswerStatus.REFUSED
    assert result.refusal_reason is RefusalReason.MODEL_DECLINED
    assert result.citations == []


async def test_ungrounded_draft_is_retried_and_the_better_draft_wins(
    closer: list[Services],
) -> None:
    llm = FakeLLM(
        "Employees receive 30 days of paid annual leave per year [S1].",  # wrong number
        "Employees receive 24 days of paid annual leave per year [S1].",  # fixed on retry
    )
    svc = await _services(llm)
    closer.append(svc)

    result = await svc.answerer.answer(_ask("How many days of annual leave do employees get?"))

    assert result.attempts == 2
    assert "previous draft" in llm.calls[1].messages[1].content  # stricter retry prompt
    assert result.grounded
    assert "24 days" in result.answer


async def test_still_ungrounded_answer_is_returned_with_warnings(closer: list[Services]) -> None:
    llm = FakeLLM("Employees receive 30 days of paid annual leave per year [S1].")
    svc = await _services(llm)
    closer.append(svc)

    result = await svc.answerer.answer(_ask("How many days of annual leave do employees get?"))

    assert result.status is AnswerStatus.ANSWERED
    assert not result.grounded
    assert any("30" in w for w in result.warnings)


async def test_answer_without_any_citation_is_refused(closer: list[Services]) -> None:
    svc = await _services(FakeLLM("Employees receive 24 days of paid annual leave per year."))
    closer.append(svc)

    result = await svc.answerer.answer(_ask("How many days of annual leave do employees get?"))

    assert result.status is AnswerStatus.REFUSED
    assert result.refusal_reason is RefusalReason.UNGROUNDED
    assert result.attempts == 2


async def test_follow_up_is_condensed_before_retrieval(closer: list[Services]) -> None:
    llm = FakeLLM(
        "How many days per week can employees work remotely?",  # condense
        "Employees may work remotely up to 3 days per week [S1].",  # answer
    )
    svc = await _services(llm)
    closer.append(svc)
    history = [
        ChatTurn("user", "Tell me about remote work"),
        ChatTurn("assistant", "Remote work is allowed with manager agreement [S1]."),
    ]

    result = await svc.answerer.answer(_ask("how many days?", history=history))

    assert result.standalone_question == "How many days per week can employees work remotely?"
    assert "Conversation:" in llm.calls[0].messages[1].content
    assert result.status is AnswerStatus.ANSWERED


async def test_condense_failure_keeps_the_topic(closer: list[Services]) -> None:
    """If the rewrite fails, search with the previous question and the follow-up together:
    the follow-up alone ("and how many days?") has lost its topic."""
    llm = FakeLLM(
        LLMUnavailableError("down"),
        "Employees may work remotely up to 3 days per week [S1].",
    )
    svc = await _services(llm)
    closer.append(svc)

    result = await svc.answerer.answer(
        _ask("and how many days per week?", history=[ChatTurn("user", "Can I work remotely?")])
    )

    assert result.standalone_question == "Can I work remotely? and how many days per week?"
    assert result.status is AnswerStatus.ANSWERED


async def test_empty_rewrite_keeps_the_topic(closer: list[Services]) -> None:
    """Reasoning models sometimes return no text for the rewrite (found with gpt-oss under
    load): the same topic-preserving fallback applies."""
    llm = FakeLLM("", "Employees may work remotely up to 3 days per week [S1].")
    svc = await _services(llm)
    closer.append(svc)

    result = await svc.answerer.answer(
        _ask("and how many days per week?", history=[ChatTurn("user", "Can I work remotely?")])
    )

    assert result.standalone_question == "Can I work remotely? and how many days per week?"


async def test_invalid_questions(closer: list[Services]) -> None:
    svc = await _services(FakeLLM("x"))
    closer.append(svc)
    with pytest.raises(InvalidQuestionError):
        await svc.answerer.answer(_ask("   "))
    with pytest.raises(InvalidQuestionError):
        await svc.answerer.answer(_ask("x" * 5000))


async def test_reranker_sees_section_context(closer: list[Services]) -> None:
    """Regression (Phase 4 eval): a section whose body never repeats its heading must still
    be rankable by the heading — the reranker gets the same context as the embeddings."""
    svc = await _services(FakeLLM("x"))
    closer.append(svc)
    await svc.retriever.retrieve("annual leave", acl_groups=["public"])
    reranker = svc.retriever._reranker
    seen: list[str] = reranker.seen  # type: ignore[union-attr]
    assert any(t.startswith("Handbook > Annual leave" + chr(10)) for t in seen)
