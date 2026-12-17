"""Pick 20 answers for the owner to label by hand; the LLM judge is checked once against them.

Only answers the gate let through are sampled: those are the ones a customer would see, and
the ones the judge must grade. Systems are hidden from the labeler, order is shuffled, and
the sample is drawn with a fixed seed from the verdict-threshold runs of S1, S2 and S3.
"""

import json
import random
from collections import defaultdict

from .benchmark_report import case_runs, load_runs
from .config import DATA, KB_DIR
from .documents import load_chunks
from .retrieval_eval import counterfactual_kb

LABELS = DATA / "labels"
SAMPLE_FILE = LABELS / "answers_to_label.json"
SEED = 2026
TOTAL = 20
PREFERRED = {"S1": 6, "S2": 7, "S3": 7}  # S1 rarely gets past the gate; its shortfall goes to S2 and S3


def sample_answers() -> list[dict]:
    chunks = {c.chunk_id: c.text for c in load_chunks(KB_DIR)}
    cf_chunks = {c.chunk_id: c.text for c in load_chunks(counterfactual_kb())}
    verdict = case_runs(load_runs(), "verdict")
    rng = random.Random(SEED)
    pool = defaultdict(list)
    for set_name, arms in verdict.items():
        for arm, runs in arms.items():
            if arm not in PREFERRED:
                continue
            for run in runs:
                for row in run["rows"]:
                    if row["status"] == "answered":
                        pool[arm].append((set_name, run["meta"]["seed"], row))
    unique = {a: len({(r["id"], r["answer"].strip()) for _, _, r in rows}) for a, rows in pool.items()}
    quota = {"S1": min(PREFERRED["S1"], unique.get("S1", 0))}
    rest = TOTAL - quota["S1"]
    quota["S2"] = min(unique.get("S2", 0), rest // 2)
    quota["S3"] = rest - quota["S2"]
    picked, seen = [], set()
    for arm, n in quota.items():
        candidates = sorted(pool[arm], key=lambda t: (t[0], t[1] or 0, t[2]["id"]))
        rng.shuffle(candidates)
        # Half that passed the rules, half that failed, so the judge sees both.
        by_pass = {
            True: [c for c in candidates if c[2]["passes"]],
            False: [c for c in candidates if not c[2]["passes"]],
        }
        order = [x for pair in zip(by_pass[True], by_pass[False], strict=False) for x in pair]
        order += [c for c in candidates if c not in order]
        took = 0
        for set_name, seed, row in order:
            key = (row["id"], row["answer"].strip())
            if key in seen or took == n:
                continue
            seen.add(key)
            took += 1
            text = cf_chunks if set_name == "counterfactual" else chunks
            picked.append(
                {
                    "set": set_name,
                    "case_id": row["id"],
                    "arm": arm,
                    "seed": seed,
                    "question": row["question"],
                    "should_abstain": row["should_abstain"],
                    "evidence": [{"chunk_id": c, "text": text[c]} for c in row["retrieved_chunks"]],
                    "answer": row["answer"],
                    "rule_passes": row["passes"],
                }
            )
    rng.shuffle(picked)
    for i, item in enumerate(picked):
        item["item"] = f"L{i + 1:02d}"
        item["split"] = "test"  # owner scope decision 2026-12-17: no tuning half, one check
    return picked


def write_sample() -> list[dict]:
    items = sample_answers()
    LABELS.mkdir(parents=True, exist_ok=True)
    meta = {
        "seed": SEED,
        "preferred_per_arm": PREFERRED,
        "source": "reports/runs/*.json at the verdict threshold",
        "questions": {
            "supported": "Is every claim in the answer backed by the evidence shown?",
            "correct": "Does it answer the customer's question correctly and usefully?",
        },
    }
    SAMPLE_FILE.write_text(json.dumps({"meta": meta, "items": items}, indent=1) + "\n")
    return items
