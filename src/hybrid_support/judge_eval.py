"""Check the judge against the owner's labels, then grade every gate-passed answer.

Judge task score, per case (mirrors the rule-based task score):
- should refuse: passes if the system abstained,
- should answer: passes if the gate let the answer through AND the judge says supported and correct.
"""

import json

from .benchmark_report import case_runs, load_runs
from .config import DATA, REPORTS
from .datasets import load_cases, load_given_references
from .documents import load_chunks
from .judge import JUDGE_MODEL, DailyLimit, cohen_kappa, judge
from .retrieval_eval import counterfactual_kb

LABELS = DATA / "labels"
SCORES = REPORTS / "judge" / "scores.json"
JUDGED_ARMS = ["S1", "S2", "S3"]


def references() -> dict[str, str]:
    refs = {k: v for k, v in load_given_references().items() if not k.startswith("_")}
    for name in ["stress", "counterfactual", "calibration"]:
        refs.update({c["id"]: c.get("reference_answer", "") for c in load_cases(name)})
    return refs


def check_against_owner(log=print) -> dict:
    items = json.loads((LABELS / "answers_to_label.json").read_text())["items"]
    owner = json.loads((LABELS / "owner_labels.json").read_text())["labels"]
    refs = references()
    rows = []
    for it in items:
        j = judge(it["question"], it["evidence"], it["answer"], refs.get(it["case_id"], ""), log)
        if j is None:
            raise RuntimeError("No GROQ_API_KEY and no cached verdicts: cannot check the judge")
        o = owner[it["item"]]
        rows.append(
            {
                "item": it["item"],
                "arm": it["arm"],
                "case_id": it["case_id"],
                "owner_supported": o["supported"] == "yes",
                "owner_correct": o["correct"] == "yes",
                "judge_supported": j["supported"] == "yes",
                "judge_correct": j["correct"] == "yes",
                "rules_pass": it["rule_passes"],
                "judge_reason": j.get("reason", ""),
            }
        )
    n = len(rows)

    def agree(a, b):
        return sum(r[a] == r[b] for r in rows)

    result = {
        "n": n,
        "judge_model": JUDGE_MODEL,
        "supported": {
            "agree": agree("owner_supported", "judge_supported"),
            "kappa": cohen_kappa([r["owner_supported"] for r in rows], [r["judge_supported"] for r in rows]),
        },
        "correct": {
            "agree": agree("owner_correct", "judge_correct"),
            "kappa": cohen_kappa([r["owner_correct"] for r in rows], [r["judge_correct"] for r in rows]),
        },
        "rules_vs_owner_correct": {
            "agree": agree("owner_correct", "rules_pass"),
            "kappa": cohen_kappa([r["owner_correct"] for r in rows], [r["rules_pass"] for r in rows]),
        },
        "rows": rows,
    }
    (REPORTS / "judge").mkdir(parents=True, exist_ok=True)
    (REPORTS / "judge" / "owner_check.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


def grade_runs(log=print) -> dict:
    """Judge every answered row of S1-S3 at the verdict threshold; returns {run_name: summary}."""
    chunks = {c.chunk_id: c.text for c in load_chunks()}
    cf_chunks = {c.chunk_id: c.text for c in load_chunks(counterfactual_kb())}
    refs = references()
    verdict = case_runs(load_runs(), "verdict")
    out, done, limited = {}, 0, False
    for set_name, arms in verdict.items():
        text = cf_chunks if set_name == "counterfactual" else chunks
        for arm in JUDGED_ARMS:
            for run in arms.get(arm, []):
                per_case = []
                for row in run["rows"]:
                    j, ungraded = None, False
                    if row["status"] == "answered":
                        ev = [{"chunk_id": c, "text": text[c]} for c in row["retrieved_chunks"]]
                        args = (row["question"], ev, row["answer"], refs.get(row["id"], ""), log)
                        try:
                            j = judge(*args, cached_only=limited)
                        except DailyLimit:
                            limited = True
                            log("  daily limit reached: the rest uses cached verdicts only; run again later")
                        ungraded = j is None
                        done += 1
                        if done % 20 == 0:
                            log(f"  judged {done} answers")
                    if row["should_abstain"]:
                        passes = row["status"] == "abstained"
                    else:
                        passes = bool(j) and j["supported"] == "yes" and j["correct"] == "yes"
                    per_case.append(
                        {
                            "id": row["id"],
                            "status": row["status"],
                            "passes": passes,
                            "judge_supported": None if j is None else j["supported"] == "yes",
                            "judge_correct": None if j is None else j["correct"] == "yes",
                            "ungraded": ungraded,
                        }
                    )
                answered = [r for r in per_case if r["judge_supported"] is not None]
                name = f"{set_name}__{arm}__{'none' if run['meta']['seed'] is None else 'seed-' + str(run['meta']['seed'])}"
                out[name] = {
                    "set": set_name,
                    "arm": arm,
                    "seed": run["meta"]["seed"],
                    "judge_task_score": round(sum(r["passes"] for r in per_case) / len(per_case), 4),
                    "answered": len(answered),
                    "supported_rate": round(sum(r["judge_supported"] for r in answered) / len(answered), 4)
                    if answered
                    else None,
                    "correct_rate": round(sum(r["judge_correct"] for r in answered) / len(answered), 4)
                    if answered
                    else None,
                    "complete": not any(r["ungraded"] for r in per_case),
                    "rows": per_case,
                }
    SCORES.write_text(
        json.dumps({"judge_model": JUDGE_MODEL, "complete": not limited, "runs": out}, indent=1) + "\n"
    )
    return out
