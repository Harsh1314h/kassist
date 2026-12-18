"""Smoke test for the hosted demo's in-process backend (run by CI, no model calls).

Starts the backend twice in one process — as Streamlit Cloud does after a code update —
and checks, through the real API, that the second backend indexed every document and
that retrieval respects the roles: HR finds the HR-only salary bands, User does not.

    PYTHONPATH=src:ui python demo/check_backend.py
"""

import json

import demo
import httpx


def sources(backend: demo.DemoBackend, role: str, query: str) -> set[str]:
    response = httpx.post(
        f"{backend.url}/v1/search",
        json={"query": query},
        headers={"Authorization": f"Bearer {backend.keys[role]}"},
        timeout=120,
    )
    response.raise_for_status()
    return {hit["source_name"] for hit in response.json()["hits"]}


def check(backend: demo.DemoBackend) -> None:
    large = demo.INDEX_ARCHIVE.exists()
    assert set(backend.keys) == {"user", "hr"}, backend.keys
    assert len(backend.documents) >= (1000 if large else 7), len(backend.documents)
    assert "travel_expense_policy.pdf" in sources(backend, "user", "business class approval")
    assert "salary_bands.md" in sources(backend, "hr", "salary band staff engineer")
    assert "salary_bands.md" not in sources(backend, "user", "salary band staff engineer")
    if large:  # a question from the large corpus finds its own document among ~1,150
        for line in demo.LARGE_QUESTIONS.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            if item["category"] == "support":
                expected = item["sources"][0]["source"]
                assert expected in sources(backend, "user", item["question"]), item
                break
        hr_band = "hr/compensation-bands-all-roles.md"
        assert hr_band in sources(backend, "hr", "salary band level 3 Data Analyst")
        assert hr_band not in sources(backend, "user", "salary band level 3 Data Analyst")


first = demo.start()
check(first)
first.stop()
second = demo.start()  # same process, as after a code update
check(second)
print("demo backend OK: indexing, roles and restart")
