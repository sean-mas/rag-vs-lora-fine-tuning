"""Run summaries and the failure taxonomy, on hand-made rows."""

from hybrid_support.benchmark import run_name, summarize
from hybrid_support.benchmark_report import FAILURES, classify


def row(
    status="answered", reason="valid citations", passes=False, should_abstain=False, forbidden=(), stale=None
):
    r = {
        "status": status,
        "reason": reason,
        "passes": passes,
        "should_abstain": should_abstain,
        "forbidden_hits": list(forbidden),
        "style_score": 1.0 if status == "answered" else None,
        "seconds": 0.1,
    }
    if stale is not None:
        r["stale_hits"], r["follows_evidence"] = stale, False
    return r


def test_every_failure_has_exactly_one_category():
    cases = {
        "gate_refused": row("abstained", "below threshold"),
        "model_declined": row("abstained", "model declined"),
        "no_citation": row("rejected", "no citation"),
        "bad_citation": row("rejected", "cites unretrieved ['x']"),
        "missing_fact": row(),
        "wrong_claim": row(forbidden=["30-day"]),
        "answered_refusal": row(should_abstain=True),
        "refusal_rejected": row("rejected", "no citation", should_abstain=True),
        "stale_value": row(stale=["30-day"]),
    }
    assert set(cases) == set(FAILURES)
    for expected, r in cases.items():
        assert classify(r) == expected
    assert classify(row(passes=True)) is None


def test_summary_counts_add_up():
    rows = [
        row(passes=True),
        row("abstained", "below threshold", should_abstain=True, passes=True),
        row("rejected", "no citation"),
        row("abstained", "model declined"),
    ]
    s = summarize(rows)
    assert s["task_score"] == 0.5 and s["answered"] + s["abstained"] + s["rejected"] == 4
    assert s["supported_pass"] == round(1 / 3, 4) and s["refusal_pass"] == 1.0
    assert s["abstained_below_threshold"] == 1


def test_run_names_are_unique_per_threshold():
    assert run_name("stress", "S3", 42, 0.47) == "stress__S3__seed-42__t0.47"
    assert run_name("stress", "S1", None, 0.3) != run_name("stress", "S1", None, 0.47)
