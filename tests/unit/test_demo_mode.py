"""The public demo's usage caps (ui/demo.py)."""

from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ui"))
import demo


def test_session_limit_is_a_sliding_hour(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    now = [1000.0]
    monkeypatch.setattr(demo.time, "monotonic", lambda: now[0])
    history: deque[float] = deque()
    assert all(demo.session_allows(history, limit=3) for _ in range(3))
    assert demo.session_allows(history, limit=3) is False
    now[0] += 3601
    assert demo.session_allows(history, limit=3) is True


def test_daily_quota_resets_each_day() -> None:
    quota = demo.DailyQuota(limit=2)
    assert quota.take() is True
    assert quota.take() is True
    assert quota.take() is False
    quota._day = "2000-01-01"  # a new day has started
    assert quota.take() is True


def test_demo_only_loads_the_fictional_corpus() -> None:
    names = {p.name for p in demo.SAMPLES.iterdir()} | {p.name for p in demo.HR_ONLY.iterdir()}
    assert "salary_bands.md" in names
    assert len(names) == 7
    assert set(demo.PERSONAS) == {"user", "hr"}  # no admin identity in the public demo


def test_suggested_questions_cover_both_roles_and_safety() -> None:
    assert set(demo.SUGGESTED) == {"everyone", "hr", "safety"}
    hr_questions = [q for _, q in demo.SUGGESTED["hr"][1]]
    assert len(hr_questions) >= 3
    everyone = " ".join(q for _, q in demo.SUGGESTED["everyone"][1]).lower()
    assert "salary" not in everyone  # salary questions belong to the HR group only


def test_large_corpus_questions_are_offered_by_collection() -> None:
    picked = demo.large_questions()
    assert {"support", "catalog", "contract", "project", "manual", "hr"} <= set(picked)
    groups = demo.suggested_groups()
    assert next(iter(groups)) == "everyone"
    assert list(groups)[-1] == "safety"
    if demo.INDEX_ARCHIVE.exists():
        assert "large" in groups
        assert len(groups["hr"][1]) > len(demo.SUGGESTED["hr"][1])  # large HR question added
