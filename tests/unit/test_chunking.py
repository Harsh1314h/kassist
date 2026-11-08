from __future__ import annotations

from itertools import pairwise

import pytest

from kassist.ingestion.chunking import Chunker, chunk_id_for, count_tokens
from kassist.ingestion.models import Block, BlockKind, Chunk, ParsedDocument, SourceType


def _doc(*blocks: Block, title: str | None = "Doc") -> ParsedDocument:
    return ParsedDocument(source_type=SourceType.MARKDOWN, blocks=list(blocks), title=title)


def _sentences(n: int, prefix: str = "S") -> str:
    return " ".join(f"{prefix}{i} has several words in it." for i in range(n))


def test_chunks_never_cross_sections() -> None:
    doc = _doc(
        Block("Alpha text.", heading_path=("A",)),
        Block("Beta text.", heading_path=("B",)),
    )
    chunks = Chunker(100, 10).chunk(doc, "d1")
    assert [(c.heading_path, c.text) for c in chunks] == [
        (("A",), "Alpha text."),
        (("B",), "Beta text."),
    ]


def test_chunks_respect_max_tokens_and_carry_overlap() -> None:
    paragraphs = "\n\n".join(_sentences(3, prefix=f"P{p}-") for p in range(12))
    chunks = Chunker(max_tokens=80, overlap_tokens=30).chunk(_doc(Block(paragraphs)), "d1")

    assert len(chunks) > 3
    assert all(c.token_count <= 80 for c in chunks)
    # Overlap: each chunk starts with the last paragraph of the previous one.
    for prev, nxt in pairwise(chunks):
        assert prev.text.split("\n\n")[-1] == nxt.text.split("\n\n")[0]


def test_oversized_paragraph_is_split_on_sentences() -> None:
    chunks = Chunker(max_tokens=64, overlap_tokens=0).chunk(_doc(Block(_sentences(30))), "d1")
    assert len(chunks) > 1
    assert all(c.token_count <= 64 for c in chunks)
    assert all(c.text.endswith(".") for c in chunks)  # no sentence cut in half


def test_giant_unpunctuated_text_falls_back_to_word_windows() -> None:
    chunks = Chunker(max_tokens=64, overlap_tokens=0).chunk(_doc(Block("word " * 500)), "d1")
    assert all(c.token_count <= 64 for c in chunks)
    assert sum(c.text.count("word") for c in chunks) == 500  # nothing lost


def test_rows_pack_without_overlap_and_cite_row_ranges() -> None:
    rows = [Block(f"sku: A-{i} | price: {i}00", kind=BlockKind.ROW, row=i) for i in range(1, 31)]
    chunks = Chunker(max_tokens=70, overlap_tokens=20).chunk(_doc(*rows), "d1")

    covered = [line for c in chunks for line in c.text.split("\n")]
    assert len(covered) == 30  # every row exactly once — no overlap for records
    assert chunks[0].location == f"rows 1-{chunks[0].row_end}"
    assert chunks[1].row_start == chunks[0].row_end + 1  # type: ignore[operator]


def test_page_range_is_tracked() -> None:
    doc = _doc(Block("Page one.", page=1), Block("Page two.", page=2))
    (chunk,) = Chunker(100, 10).chunk(doc, "d1")
    assert (chunk.page_start, chunk.page_end, chunk.location) == (1, 2, "pp. 1-2")


def test_embed_text_has_context_without_repeating_title() -> None:
    doc = _doc(Block("24 days.", heading_path=("Handbook", "Annual leave")), title="Handbook")
    (chunk,) = Chunker(100, 10).chunk(doc, "d1")
    assert chunk.text == "24 days."
    assert chunk.embed_text == "Handbook > Annual leave\n\n24 days."


def test_chunk_ids_are_deterministic_per_document_and_index() -> None:
    doc = _doc(Block("a"), Block("b", heading_path=("x",)))
    first = Chunker(100, 10).chunk(doc, "doc-1")
    second = Chunker(100, 10).chunk(doc, "doc-1")
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert first[0].chunk_id == chunk_id_for("doc-1", 0)
    assert chunk_id_for("doc-1", 0) != chunk_id_for("doc-2", 0)


def test_invalid_overlap_rejected() -> None:
    with pytest.raises(ValueError, match="overlap"):
        Chunker(max_tokens=100, overlap_tokens=60)


def test_count_tokens_counts_words_and_punctuation() -> None:
    assert count_tokens("Hello, world!") == 4


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"page_start": 3, "page_end": 3}, "p. 3"),
        ({"row_start": 5, "row_end": 5}, "row 5"),
        ({}, None),
    ],
)
def test_chunk_location(kwargs: dict[str, int], expected: str | None) -> None:
    chunk = Chunk("id", "d", 0, "t", "t", 1, **kwargs)  # type: ignore[arg-type]
    assert chunk.location == expected
