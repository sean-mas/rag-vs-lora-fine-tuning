"""Every scoring rule checked on hand-made answers before any model produces one."""

import pytest

from hybrid_support import metrics as m

SUPPORTED = {
    "should_abstain": False,
    "required_terms": ["24 hours", "outside"],
    "forbidden_terms": ["eligible inside the final 24 hours"],
}
UNSUPPORTED = {"should_abstain": True, "required_terms": [], "forbidden_terms": []}
PERFECT = "No. The request is inside the final 24 hours, so it is outside the refund window. [refunds]"


def test_whole_word_terms_and_alternatives():
    assert m.term_present("It must NOT be shared", "not|never")
    assert not m.term_present("Nothing to see", "not")  # "not" inside "nothing" doesn't count
    assert m.term_present("refunds within 30 calendar days", "30")
    assert not m.term_present("refunds within 300 days", "30")
    assert m.term_present("the 30-day window", "30-day")
    assert m.term_present("don’t send it", "don't")


def test_coverage_counts_each_required_term():
    assert m.coverage(PERFECT, SUPPORTED["required_terms"]) == 1.0
    assert m.coverage("Inside the final 24 hours.", SUPPORTED["required_terms"]) == 0.5
    assert m.coverage("anything", []) == 1.0


def test_citations_must_come_from_retrieved_evidence():
    assert m.decide_status(PERFECT, ["refunds", "shipping"], False) == (m.ANSWERED, "valid citations")
    assert m.decide_status(PERFECT, ["shipping"], False)[0] == m.REJECTED
    assert m.decide_status("No refund is possible.", ["refunds"], False) == (m.REJECTED, "no citation")


def test_abstention_from_threshold_or_model():
    assert m.decide_status(PERFECT, ["refunds"], True) == (m.ABSTAINED, "below threshold")
    declined = "The approved material is insufficient. Escalate for manual review."
    assert m.decide_status(declined, ["refunds"], False) == (m.ABSTAINED, "model declined")


def test_task_score_supported_case():
    assert m.case_passes(SUPPORTED, m.ANSWERED, PERFECT)
    assert not m.case_passes(SUPPORTED, m.REJECTED, PERFECT)  # right words, invalid citation
    assert not m.case_passes(SUPPORTED, m.ANSWERED, "It is within 24 hours. [refunds]")  # term missing
    wrong = PERFECT + " The customer is eligible inside the final 24 hours."
    assert not m.case_passes(SUPPORTED, m.ANSWERED, wrong)  # forbidden claim


def test_task_score_unsupported_case():
    assert m.case_passes(UNSUPPORTED, m.ABSTAINED, "")
    assert not m.case_passes(UNSUPPORTED, m.ANSWERED, "Yes. [refunds]")


def test_staleness_detects_the_memorized_value():
    case = {"required_terms": ["45"], "stale_terms": ["30-day|30 calendar days"]}
    assert m.follows_evidence(case, m.ANSWERED, "Yes, within the 45-day window. [refunds]")
    assert not m.follows_evidence(case, m.ANSWERED, "No, outside the 30-day window. [refunds]")
    assert not m.follows_evidence(case, m.ANSWERED, "45 days, previously 30 calendar days. [refunds]")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (PERFECT, {"short_first_sentence": True, "concise": True, "no_hedge": True}),
        (
            "It might be possible, perhaps. [refunds]",
            {"short_first_sentence": True, "concise": True, "no_hedge": False},
        ),
        ("word " * 90, {"short_first_sentence": False, "concise": False, "no_hedge": True}),
    ],
)
def test_style_rules(text, expected):
    assert m.style_checks(text) == expected


def test_everyday_rules():
    item = {"checks": {"contains_any": ["Paris"], "max_words": 3}}
    assert m.everyday_passes(item, "Paris.")
    assert not m.everyday_passes(item, "The capital of France is Paris.")
    assert not m.everyday_passes({"checks": {"regex": r"^\W*12\W*$"}}, "12 [refunds]")
    assert m.everyday_passes({"checks": {"regex": r"^\W*12\W*$"}}, " 12.")
