from __future__ import annotations

import pytest

from kassist.generation.context import pack_context
from kassist.generation.prompts import PromptNotFoundError, load_prompt
from kassist.retrieval.models import RetrievedChunk


def _chunk(i: int, text: str, **kw: object) -> RetrievedChunk:
    defaults: dict[str, object] = {
        "chunk_id": f"c{i}",
        "document_id": "d1",
        "source_name": "handbook.md",
        "title": "Handbook",
        "text": text,
        "heading_path": ("Handbook", "Leave"),
        "location": None,
        "chunk_index": i,
        "fused_score": 0.5,
    }
    defaults.update(kw)
    return RetrievedChunk(**defaults)  # type: ignore[arg-type]


def test_prompts_load_with_ids_and_render_safely() -> None:
    prompt = load_prompt("answer_v1")
    # Braces/dollar signs in retrieved text must not break or inject into the template.
    system, user = prompt.render(context='{"cost": "$5 {x}"}', question="What?")

    assert prompt.id == "answer_v1"
    assert "NO_ANSWER" in system.content
    assert '{"cost": "$5 {x}"}' in user.content
    assert user.content.endswith("Question: What?")


def test_retry_suffix_only_on_retry() -> None:
    prompt = load_prompt("answer_v1")
    _, first = prompt.render(context="c", question="q")
    _, retry = prompt.render(retry=True, context="c", question="q")
    assert "previous draft" not in first.content
    assert "previous draft" in retry.content


@pytest.mark.parametrize(
    "prompt_id", ["answer_v1", "answer_v2", "condense_v1", "condense_v2", "judge_v1"]
)
def test_every_shipped_prompt_loads_and_renders(prompt_id: str) -> None:
    prompt = load_prompt(prompt_id)
    values = {
        "context": "c",
        "question": "q",
        "history": "User: hi",
        "reference": "r",
        "answer": "a",
        "sources": "s",
    }
    system, user = prompt.render(**values)
    assert prompt.id == prompt_id
    assert system.content
    assert "q" in user.content


def test_unknown_prompt_version() -> None:
    with pytest.raises(PromptNotFoundError):
        load_prompt("answer_v99")


def test_context_is_labelled_with_citation_headers() -> None:
    packed = pack_context([_chunk(0, "Leave is 24 days."), _chunk(1, "Carry over 5.")], 500)

    assert [s.label for s in packed.sources] == ["S1", "S2"]
    assert packed.text.startswith("[S1] Handbook > Leave\nLeave is 24 days.")
    assert packed.dropped == 0


def test_context_respects_budget_and_skips_duplicates() -> None:
    long_text = "word " * 300
    packed = pack_context(
        [_chunk(0, "short one"), _chunk(1, long_text), _chunk(2, "short one"), _chunk(3, "tiny")],
        max_tokens=60,
    )
    assert [s.chunk.chunk_id for s in packed.sources] == ["c0", "c3"]  # long dropped, dup skipped
    assert packed.dropped == 1


def test_citation_label_formats() -> None:
    row_chunk = _chunk(0, "x", title="Product catalog", heading_path=(), location="rows 1-9")
    assert row_chunk.citation_label == "Product catalog, rows 1-9"


def test_length_sorted_scoring_restores_original_order() -> None:
    from kassist.retrieval.reranker import score_length_sorted

    seen: list[list[str]] = []

    def fake_batch(items: list[str]) -> list[float]:
        seen.append(items)
        return [float(len(t)) for t in items]

    texts = ["ccc", "a", "bb"]
    assert score_length_sorted(fake_batch, texts) == [3.0, 1.0, 2.0]
    assert seen == [["a", "bb", "ccc"]]  # model saw them shortest-first
