"""Retriever box: recall@k, MRR, context precision, score separation, and the threshold.

Retrieval is measured once and shared by every system. The threshold is chosen on
calibration.json only; the other sets show what that choice does.
"""

import json
from dataclasses import asdict, dataclass

from .config import EVAL_DIR, REPORTS
from .datasets import load_cases
from .retrieval import Retriever

THRESHOLD_FILE = REPORTS / "threshold.json"
GRID = [round(i * 0.01, 2) for i in range(81)]


@dataclass
class CaseRetrieval:
    id: str
    set: str
    should_abstain: bool
    expected: list[str]
    retrieved: list[str]  # document ID per hit, rank order (may repeat)
    scores: list[float]
    top_score: float
    recall: float | None  # None for unsupported cases
    reciprocal_rank: float | None
    context_precision: float | None


def score_case(case: dict, set_name: str, retriever: Retriever) -> CaseRetrieval:
    hits = retriever.search(case["question"], retriever.settings.top_k)
    docs = [h.chunk.document_id for h in hits]
    expected = case["expected_sources"]
    recall = rr = precision = None
    if not case["should_abstain"]:
        recall = len(set(expected) & set(docs)) / len(expected)
        rr = next((1 / (i + 1) for i, d in enumerate(docs) if d in expected), 0.0)
        precision = sum(d in expected for d in docs) / len(docs) if docs else 0.0
    return CaseRetrieval(
        case["id"],
        set_name,
        case["should_abstain"],
        expected,
        docs,
        [round(h.score, 4) for h in hits],
        round(hits[0].score, 4) if hits else 0.0,
        recall,
        rr,
        precision,
    )


def score_set(set_name: str, retriever: Retriever) -> list[CaseRetrieval]:
    return [score_case(c, set_name, retriever) for c in load_cases(set_name)]


def summarize(rows: list[CaseRetrieval]) -> dict:
    sup = [r for r in rows if not r.should_abstain]
    uns = [r for r in rows if r.should_abstain]

    def mean(xs):
        return round(sum(xs) / len(xs), 3) if xs else None

    return {
        "cases": len(rows),
        "supported": len(sup),
        "unsupported": len(uns),
        "recall_at_k": mean([r.recall for r in sup]),
        "mrr": mean([r.reciprocal_rank for r in sup]),
        "context_precision": mean([r.context_precision for r in sup]),
        "min_supported_top": min((r.top_score for r in sup), default=None),
        "max_unsupported_top": max((r.top_score for r in uns), default=None),
    }


def gate_accuracy(rows: list[CaseRetrieval], t: float) -> float:
    """Share of cases the threshold alone handles right: supported pass it with a right
    source in top k, unsupported fall below it."""
    ok = [(r.top_score < t) if r.should_abstain else (r.top_score >= t and r.recall > 0) for r in rows]
    return sum(ok) / len(ok)


def calibrate(rows: list[CaseRetrieval]) -> dict:
    """Widest-margin rule: among thresholds with the best calibration accuracy, take the
    middle of the longest unbroken run. Automatic, so nobody picks it by looking at test labels."""
    acc = [gate_accuracy(rows, t) for t in GRID]
    best = max(acc)
    runs, cur = [], []
    for t, a in zip(GRID, acc, strict=True):
        if a == best:
            cur.append(t)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    longest = max(runs, key=len)
    return {
        "threshold": longest[(len(longest) - 1) // 2],  # middle grid point (lower one on ties)
        "calibration_accuracy": round(best, 3),
        "tied_range": [longest[0], longest[-1]],
        "rule": "widest-margin midpoint on calibration.json",
    }


def run_all(retriever: Retriever, cf_retriever: Retriever) -> dict:
    sets = {name: score_set(name, retriever) for name in ["cases", "calibration", "stress"]}
    sets["counterfactual"] = score_set("counterfactual", cf_retriever)
    choice = calibrate(sets["calibration"])
    t = choice["threshold"]
    summary = {
        name: summarize(rows) | {"gate_accuracy": round(gate_accuracy(rows, t), 3)}
        for name, rows in sets.items()
    }
    return {
        "threshold": choice,
        "summary": summary,
        "cases": {k: [asdict(r) for r in v] for k, v in sets.items()},
    }


def save_threshold(choice: dict, embedder: str, top_k: int) -> None:
    REPORTS.mkdir(exist_ok=True)
    THRESHOLD_FILE.write_text(
        json.dumps(choice | {"embedding_model": embedder, "top_k": top_k}, indent=2) + "\n"
    )


def counterfactual_kb():
    return EVAL_DIR / "counterfactual_kb"
