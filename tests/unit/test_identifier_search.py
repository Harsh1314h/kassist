"""Exact identifiers in a question (SKUs, error codes) find the passage that names them."""

from __future__ import annotations

from kassist.retrieval.retriever import HybridRetriever, find_identifiers
from tests.fakes import OverlapReranker, make_service

ROWS = "\n".join(
    f"OX-NET-{2000 + i},Router {i},Networking,{10_000 + i * 100},12" for i in range(400)
)
CATALOG = ("SKU,Product,Category,List price (INR),Warranty (months)\n" + ROWS).encode()


def test_identifiers_are_recognised() -> None:
    assert find_identifiers("What is the list price of SKU OX-NET-2301?") == ["OX-NET-2301"]
    assert find_identifiers("How do I fix error e-8011 on the hub?") == ["E-8011"]
    assert find_identifiers("Is the follow-up e-mail sent?") == []  # no digits: not a code
    assert find_identifiers("A-1 B-2 C-3 D-4") == ["A-1", "B-2", "C-3"]  # bounded


async def test_a_row_named_by_its_sku_is_found_among_hundreds() -> None:
    service = make_service(max_tokens=80, overlap_tokens=10)
    result = await service.ingest(CATALOG, "catalog.csv")
    assert result.chunk_count > 20  # the target row sits in one of many similar chunks

    retriever = HybridRetriever(
        store=service.store,
        dense=service._dense,
        sparse=service._sparse,
        reranker=OverlapReranker(),
        candidates=3,  # tiny on purpose: the semantic arms alone would miss the row
        top_n=3,
    )
    hit = await retriever.retrieve("What is the list price of OX-NET-2301?", acl_groups=["public"])
    assert any("OX-NET-2301" in c.text for c in hit.chunks)


async def test_identifier_search_respects_access_control() -> None:
    service = make_service()
    await service.ingest(b"# Secret\n\nProject code ZX-9001 budget is 42 lakh.\n", "s.md", ["hr"])
    retriever = HybridRetriever(
        store=service.store, dense=service._dense, sparse=service._sparse, reranker=None, top_n=3
    )
    staff = await retriever.retrieve("What is ZX-9001?", acl_groups=["public", "all-staff"])
    hr = await retriever.retrieve("What is ZX-9001?", acl_groups=["public", "hr"])
    assert not any("ZX-9001" in c.text for c in staff.chunks)
    assert any("ZX-9001" in c.text for c in hr.chunks)


def test_exact_matches_keep_a_place_in_the_top_n() -> None:
    from kassist.retrieval.models import RetrievedChunk
    from kassist.retrieval.retriever import keep_exact_matches

    def chunk(i: int, text: str) -> RetrievedChunk:
        return RetrievedChunk(
            chunk_id=str(i),
            document_id="d",
            source_name="catalog.csv",
            title=None,
            text=text,
            heading_path=(),
            location=None,
            chunk_index=i,
            fused_score=0.0,
        )

    ranked = [chunk(i, f"rows OX-NET-{1000 + i}") for i in range(8)] + [chunk(8, "OX-NET-2301 row")]
    kept = keep_exact_matches(ranked, ["OX-NET-2301"], top_n=6)
    assert len(kept) == 6
    assert kept[-1].text == "OX-NET-2301 row"  # replaced the weakest
    assert kept[:5] == ranked[:5]
    assert keep_exact_matches(ranked, [], top_n=6) == ranked[:6]
