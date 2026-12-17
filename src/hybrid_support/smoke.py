"""Regression invariants checked in CI with the real model on CPU (eval-smoke.yml).

These must hold at 100% whatever the model writes, so a failure means broken code,
not a weak model. Answer quality is measured by the benchmark, not here.
"""

from .config import Settings
from .datasets import load_cases
from .generation import Generator
from .metrics import ANSWERED, citations
from .pipeline import answer
from .retrieval import Retriever

STATUSES = {"answered", "abstained", "rejected"}


def run_smoke(settings: Settings, adapter_path: str) -> tuple[list[str], list[dict]]:
    retriever = Retriever(settings)
    gen = Generator(settings, {"smoke": adapter_path})
    failures, rows = [], []
    for case in load_cases("cases"):
        pair = {}
        for arm in ["S1", "S3"]:
            a = answer(case["question"], arm, retriever, gen, adapter="smoke")
            pair[arm] = a
            rows.append({"id": case["id"], **a.as_dict()})
            if a.status not in STATUSES:
                failures.append(f"{case['id']} {arm}: unknown status {a.status!r}")
            if a.status == ANSWERED and not set(citations(a.answer)) <= set(a.retrieved_sources):
                failures.append(f"{case['id']} {arm}: accepted an answer citing unretrieved sources")
            if a.top_score is not None and a.top_score < settings.min_score and a.status != "abstained":
                failures.append(f"{case['id']} {arm}: below threshold but not abstained")
        if pair["S1"].retrieved_chunks != pair["S3"].retrieved_chunks:
            failures.append(f"{case['id']}: S1 and S3 saw different evidence")
    s1 = [r["answer"] for r in rows if r["arm"] == "S1"]
    s3 = [r["answer"] for r in rows if r["arm"] == "S3"]
    if s1 == s3:
        failures.append("the adapter changed no answer: it is probably not loaded")
    return failures, rows
