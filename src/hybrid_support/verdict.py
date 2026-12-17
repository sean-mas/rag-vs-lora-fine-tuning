"""Apply the frozen decision rule (docs/decision-rule.md) to the run files and print the verdict.

Statistics:
- paired bootstrap over cases x seeds (2,000 resamples, fixed seed): each resample draws 40 cases and
  5 adapter seeds with replacement; the difference is S3 (mean over the drawn seeds) minus the prompt
  arm on the same drawn cases. The 2.5th and 97.5th percentiles give the 95% interval.
- exact McNemar test on the per-case outcome (S3 = majority of its 5 seeds) vs the other arm.
"""

import json
import random
from math import comb
from statistics import mean

from .benchmark_report import case_runs, load_runs
from .config import REPORTS

BOOTSTRAP = 2000
BOOT_SEED = 2026
MIN_GAIN = 0.10
NEAR_REPEATS = ["eval-annual-refund", "eval-standard-shipping"]


def _passes(run: dict) -> dict[str, bool]:
    return {r["id"]: r["passes"] for r in run["rows"]}


def paired_bootstrap(s3_runs: list[dict], other: dict, n: int = BOOTSTRAP, seed: int = BOOT_SEED) -> dict:
    ids = [r["id"] for r in other["rows"]]
    o = _passes(other)
    s3 = [_passes(r) for r in s3_runs]
    rng = random.Random(seed)
    diffs = []
    for _ in range(n):
        cs = [rng.choice(ids) for _ in ids]
        ss = [rng.choice(s3) for _ in s3]
        a = mean(mean(s[c] for c in cs) for s in ss)
        b = mean(o[c] for c in cs)
        diffs.append(a - b)
    diffs.sort()
    point = mean(mean(s[c] for c in ids) for s in s3) - mean(o[c] for c in ids)
    return {
        "diff": round(point, 4),
        "ci95": [round(diffs[int(0.025 * n)], 4), round(diffs[int(0.975 * n) - 1], 4)],
    }


def mcnemar(s3_runs: list[dict], other: dict) -> dict:
    o = _passes(other)
    s3 = [_passes(r) for r in s3_runs]
    maj = {c: sum(s[c] for s in s3) > len(s3) / 2 for c in o}
    b = sum(maj[c] and not o[c] for c in o)  # S3 right, other wrong
    c_ = sum(o[c] and not maj[c] for c in o)  # other right, S3 wrong
    n = b + c_
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c_) + 1)) / 2**n)
    return {"s3_only": b, "other_only": c_, "p_value": round(p, 4)}


def _summary_mean(runs: list[dict], key: str) -> float:
    return round(mean(r["summary"][key] for r in runs), 4)


def _forgetting(runs: list[dict]) -> dict:
    out = {}
    for name, key in [("everyday", "pass_rate"), ("arc_easy", "accuracy")]:
        rs = [r for r in runs if r["meta"]["set"] == name]
        base = next(r["summary"][key] for r in rs if r["meta"]["seed"] is None)
        adapters = [r["summary"][key] for r in rs if r["meta"]["seed"] is not None]
        out[name] = {"base": base, "adapter_mean": round(mean(adapters), 4), "adapters": adapters}
    return out


def _subset(run: dict, drop: list[str]) -> dict:
    rows = [r for r in run["rows"] if r["id"] not in drop]
    return {
        "rows": rows,
        "meta": run["meta"],
        "summary": {"task_score": round(mean(r["passes"] for r in rows), 4)},
    }


def decide() -> dict:
    runs = load_runs()
    v = case_runs(runs, "verdict")
    stress, cf = v["stress"], v["counterfactual"]
    s3 = stress["S3"]
    prompt_scores = {a: stress[a][0]["summary"]["task_score"] for a in ["S1", "S2"]}
    best = max(prompt_scores, key=prompt_scores.get)
    s3_score = _summary_mean(s3, "task_score")

    c1_stats = paired_bootstrap(s3, stress[best][0])
    gain = round(s3_score - prompt_scores[best], 4)
    c1 = gain >= MIN_GAIN and c1_stats["ci95"][0] > 0

    s3_refusals = mean(r["summary"]["correct_refusals"] for r in s3)
    best_refusals = stress[best][0]["summary"]["correct_refusals"]
    c2 = s3_refusals >= best_refusals - 1

    s3_follow = _summary_mean(cf["S3"], "follows_evidence")
    s2_follow = cf["S2"][0]["summary"]["follows_evidence"]
    c3 = s3_follow >= round(s2_follow - 1 / 12, 4)

    fg = _forgetting(runs)
    c4 = (
        fg["everyday"]["adapter_mean"] >= fg["everyday"]["base"] - 1 / 20
        and fg["arc_easy"]["adapter_mean"] >= fg["arc_easy"]["base"] - 0.03
    )

    if not c1:
        label = "Reject"
        note = "not proven" if gain >= MIN_GAIN else "gain below +0.10"
    elif c2 and c3 and c4:
        label, note = "Keep", ""
    else:
        label = "Revise"
        note = "fails " + ", ".join(n for n, ok in [("C2", c2), ("C3", c3), ("C4", c4)] if not ok)

    # Required by the brief: baseline RAG vs hybrid, on the given cases and on stress.
    given = v["cases"]
    brief = {
        "stress": {**paired_bootstrap(s3, stress["S1"][0]), **mcnemar(s3, stress["S1"][0])},
        "given": {**paired_bootstrap(given["S3"], given["S1"][0]), **mcnemar(given["S3"], given["S1"][0])},
        "given_without_near_repeats": paired_bootstrap(
            [_subset(r, NEAR_REPEATS) for r in given["S3"]], _subset(given["S1"][0], NEAR_REPEATS)
        ),
    }
    result = {
        "verdict": label,
        "note": note,
        "best_prompt_arm": best,
        "conditions": {
            "C1": {
                "holds": c1,
                "s3": s3_score,
                "best_prompt_arm": prompt_scores[best],
                "gain": gain,
                "required_gain": MIN_GAIN,
                **c1_stats,
                "mcnemar": mcnemar(s3, stress[best][0]),
                "s3_seeds": [r["summary"]["task_score"] for r in s3],
            },
            "C2": {
                "holds": c2,
                "s3_correct_refusals": s3_refusals,
                "best_prompt_arm": best_refusals,
                "of": 13,
            },
            "C3": {"holds": c3, "s3_follows_evidence": s3_follow, "s2_follows_evidence": s2_follow},
            "C4": {"holds": c4, **fg},
        },
        "baseline_vs_hybrid": brief,
        "bootstrap": {"resamples": BOOTSTRAP, "seed": BOOT_SEED, "unit": "cases x seeds"},
    }
    (REPORTS / "verdict.json").write_text(json.dumps(result, indent=1) + "\n")
    return result
