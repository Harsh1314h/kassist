from __future__ import annotations

import pytest

from kassist.generation.citations import is_refusal, snippet, verify

SOURCES = {
    "S1": "Full-time employees receive 24 days of paid annual leave per calendar year, "
    "accrued at 2 days per month. Up to 5 unused days may be carried over.",
    "S2": "Nightly hotel limits, including taxes: Tier 1 cities (Mumbai, Delhi NCR, Bengaluru) "
    "INR 9,000; Tier 2 cities INR 6,000.",
}


def test_fully_supported_answer() -> None:
    report = verify(
        "Employees get 24 days of paid annual leave per year [S1]. "
        "The hotel limit in Bengaluru is INR 9,000 per night [S2].",
        SOURCES,
    )
    assert report.cited == ("S1", "S2")
    assert report.invalid == ()
    assert report.grounding_score == 1.0


def test_hallucinated_number_is_caught() -> None:
    report = verify("Employees get 30 days of paid annual leave per year [S1].", SOURCES)
    (sentence,) = report.factual_sentences
    assert not sentence.supported
    assert sentence.missing_numbers == ("30",)
    assert report.grounding_score == 0.0


def test_citing_the_wrong_source_is_caught() -> None:
    report = verify("The hotel limit in Bengaluru is INR 9,000 per night [S1].", SOURCES)
    assert report.grounding_score == 0.0


def test_uncited_factual_sentence_is_counted() -> None:
    report = verify("Employees get 24 days of paid annual leave per year.", SOURCES)
    assert report.uncited == 1
    assert report.cited == ()


def test_invented_labels_are_removed_from_the_answer() -> None:
    report = verify("Employees get 24 days of annual leave [S7][S1].", SOURCES)
    assert report.invalid == ("S7",)
    assert report.cited == ("S1",)
    assert "[S7]" not in report.answer
    assert report.answer.endswith("[S1].")


@pytest.mark.parametrize("marker", ["[S1, S2]", "[S1; S2]", "[S1,2]", "[s1][s2]"])
def test_citation_formats_are_normalised(marker: str) -> None:
    report = verify(f"Leave is 24 days and the Bengaluru hotel cap is 9000 {marker}.", SOURCES)
    assert report.cited == ("S1", "S2")
    assert report.grounding_score == 1.0


def test_bullets_and_coverage_statements() -> None:
    report = verify(
        "Here is what applies:\n- Annual leave is 24 days [S1].\n"
        "- The dress code is not covered by the documents.",
        SOURCES,
    )
    assert report.uncited == 0  # lead-in and "not covered" need no citation
    assert report.grounding_score == 1.0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("NO_ANSWER", True),
        ("NO_ANSWER.", True),
        ("  NO_ANSWER  [S1]", True),
        ("Leave is 24 days [S1].", False),
        ("Leave is 24 days [S1]. The rest is NO_ANSWER for the carry-over rules though.", False),
    ],
)
def test_is_refusal(text: str, expected: bool) -> None:
    assert is_refusal(text) is expected


def test_snippet_truncates_on_word_boundary() -> None:
    text = "word " * 100
    out = snippet(text, max_chars=30)
    assert len(out) <= 30
    assert out.endswith("…")
    assert not out.endswith(" …")


# Regression: exact shapes captured from openai/gpt-oss-120b on Groq (2026-11-07), which
# were wrongly refused as "ungrounded" before normalisation existed.
NNBSP, NBHY, LBR, RBR, DAGGER = chr(0x202F), chr(0x2011), chr(0x3010), chr(0x3011), chr(0x2020)


@pytest.mark.parametrize(
    "answer",
    [
        f"Full{NBHY}time employees receive{NNBSP}24{NNBSP}days of paid annual leave per "
        f"calendar year{LBR}S1{RBR}",
        f"Employees get 24 days of paid annual leave {LBR}S1{DAGGER}L1-L3{RBR}.",
        f"Employees get 24 days of paid annual leave {chr(0xFF3B)}S1{chr(0xFF3D)}.",
    ],
)
def test_model_specific_citation_styles_are_recognised(answer: str) -> None:
    report = verify(answer, SOURCES)
    assert report.cited == ("S1",)
    assert report.grounding_score == 1.0
    assert "[S1]" in report.answer  # users see one consistent citation style
    assert NNBSP not in report.answer


def test_lenticular_no_answer_is_a_refusal() -> None:
    assert is_refusal(f"NO_ANSWER{LBR}S1{RBR}")
