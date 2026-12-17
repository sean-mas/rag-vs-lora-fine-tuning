"""Run every system on every eval set and write one run file per (set, arm, seed, threshold).

Run files in reports/runs/ are the only source for numbers in the README, docs and slides.
Each row keeps the question, retrieved chunks, raw answer, status and every rule-based score,
so any number can be traced back to the answers behind it.

S1 and S2 decode greedily, so they run once (seed "none"); S3 runs once per adapter seed.
"""

import hashlib
import json
import subprocess
from datetime import UTC, datetime

from .config import REPORTS, ROOT, Settings
from .datasets import load_benchmark, load_cases, load_everyday
from .generation import Generator
from .metrics import (
    ABSTAINED,
    ANSWERED,
    REJECTED,
    case_passes,
    coverage,
    everyday_passes,
    follows_evidence,
    forbidden_hits,
    style_score,
)
from .pipeline import ARMS, answer
from .prompts import SYSTEM
from .retrieval import Retriever
from .retrieval_eval import counterfactual_kb
from .training import SEEDS, adapter_dir

RUNS = REPORTS / "runs"
CASE_SETS = ["cases", "stress", "counterfactual"]
WHAT_IF_THRESHOLD = 0.30  # pre-registered in docs/decision-rule.md; reported, never used for the verdict


def _git() -> dict:
    def run(*args):
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=False
        ).stdout.strip()

    return {"commit": run("rev-parse", "--short", "HEAD"), "dirty": bool(run("status", "--porcelain", "src"))}


def _meta(settings: Settings, **extra) -> dict:
    return {
        **extra,
        "base_model": settings.base_model,
        "base_model_revision": settings.base_model_revision,
        "embedding_model": settings.embedding_model,
        "top_k": settings.top_k,
        "max_new_tokens": settings.max_new_tokens,
        "decoding": "greedy",
        "prompt_sha256": hashlib.sha256(SYSTEM.encode()).hexdigest()[:12],
        "git": _git(),
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def run_name(set_name: str, arm: str, seed: int | None, threshold: float | None = None) -> str:
    t = "" if threshold is None else f"__t{threshold:.2f}"
    return f"{set_name}__{arm}__{'none' if seed is None else f'seed-{seed}'}{t}"


def score_row(case: dict, set_name: str, a) -> dict:
    row = {
        "id": case["id"],
        "category": case.get("category"),
        "should_abstain": case["should_abstain"],
        **a.as_dict(),
    }
    row["passes"] = case_passes(case, a.status, a.answer)
    row["required_coverage"] = None if case["should_abstain"] else coverage(a.answer, case["required_terms"])
    row["forbidden_hits"] = forbidden_hits(a.answer, case["forbidden_terms"])
    row["style_score"] = style_score(a.answer) if a.status == ANSWERED else None
    if set_name == "counterfactual":
        row["follows_evidence"] = follows_evidence(case, a.status, a.answer)
        row["stale_hits"] = forbidden_hits(a.answer, case["stale_terms"])
        row["memorized"] = case["memorized"]
    return row


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    sup = [r for r in rows if not r["should_abstain"]]
    uns = [r for r in rows if r["should_abstain"]]
    answered = [r for r in rows if r["status"] == ANSWERED]
    styled = [r["style_score"] for r in answered if r["style_score"] is not None]
    out = {
        "n": n,
        "task_score": round(sum(r["passes"] for r in rows) / n, 4),
        "supported_pass": round(sum(r["passes"] for r in sup) / len(sup), 4) if sup else None,
        "refusal_pass": round(sum(r["passes"] for r in uns) / len(uns), 4) if uns else None,
        "correct_refusals": sum(r["passes"] for r in uns),
        "answered": len(answered),
        "abstained": sum(r["status"] == ABSTAINED for r in rows),
        "rejected": sum(r["status"] == REJECTED for r in rows),
        "abstained_below_threshold": sum(r["reason"] == "below threshold" for r in rows),
        "mean_style": round(sum(styled) / len(styled), 4) if styled else None,
        "mean_seconds": round(sum(r["seconds"] for r in rows) / n, 3),
    }
    if rows and "follows_evidence" in rows[0]:
        out["follows_evidence"] = round(sum(r["follows_evidence"] for r in rows) / n, 4)
        out["stale_answers"] = sum(bool(r["stale_hits"]) for r in rows)
    return out


def _write(name: str, meta: dict, rows: list[dict], summary: dict) -> str:
    RUNS.mkdir(parents=True, exist_ok=True)
    path = RUNS / f"{name}.json"
    path.write_text(json.dumps({"meta": meta, "summary": summary, "rows": rows}, indent=1) + "\n")
    return path.relative_to(ROOT).as_posix()


def load_generator(settings: Settings, seeds: list[int]) -> Generator:
    adapters = {}
    for s in seeds:
        path = adapter_dir(settings, s)
        if not path.exists():
            raise FileNotFoundError(f"No adapter at {path}: run `uv run hybrid train --all-seeds` first")
        adapters[f"seed-{s}"] = str(path)
    return Generator(settings, adapters)


def run_case_sets(
    settings: Settings, gen: Generator, seeds: list[int], arms: list[str], log=print
) -> list[str]:
    main_r = Retriever(settings)
    retrievers = {
        "main": main_r,
        "cf": Retriever(settings, kb_dir=counterfactual_kb(), embedder=main_r.embedder),
    }
    written = []
    for threshold, role in [(settings.min_score, "verdict"), (WHAT_IF_THRESHOLD, "what-if")]:
        for set_name in CASE_SETS:
            cases = load_cases(set_name)
            r = retrievers["cf" if set_name == "counterfactual" else "main"]
            for arm in arms:
                for seed in seeds if ARMS[arm]["adapter"] else [None]:
                    adapter = f"seed-{seed}" if seed is not None else None
                    rows = [
                        score_row(c, set_name, answer(c["question"], arm, r, gen, adapter, threshold))
                        for c in cases
                    ]
                    meta = _meta(
                        settings,
                        set=set_name,
                        arm=arm,
                        arm_label=ARMS[arm]["label"],
                        seed=seed,
                        threshold=threshold,
                        threshold_role=role,
                        knowledge_base="counterfactual_kb"
                        if set_name == "counterfactual"
                        else "knowledge_base",
                    )
                    summary = summarize(rows)
                    written.append(_write(run_name(set_name, arm, seed, threshold), meta, rows, summary))
                    log(
                        f"{set_name:<15} {arm} {seed or '-':>4} t={threshold:.2f}  task {summary['task_score']:.3f}  "
                        f"ans/abs/rej {summary['answered']}/{summary['abstained']}/{summary['rejected']}"
                    )
    return written


def run_forgetting(settings: Settings, gen: Generator, seeds: list[int], log=print) -> list[str]:
    """Base model vs base + adapter, no retrieval and no support prompt: did training break general skills?"""
    written = []
    everyday, arc = load_everyday(), load_benchmark()
    for seed in [None, *seeds]:
        adapter = f"seed-{seed}" if seed is not None else None
        rows = []
        for item in everyday:
            text, secs = gen.generate([{"role": "user", "content": item["prompt"]}], adapter)
            rows.append(
                {
                    "id": item["id"],
                    "prompt": item["prompt"],
                    "answer": text,
                    "seconds": secs,
                    "passes": everyday_passes(item, text),
                }
            )
        summary = {"n": len(rows), "pass_rate": round(sum(r["passes"] for r in rows) / len(rows), 4)}
        written.append(
            _write(
                run_name("everyday", "S3" if seed else "base", seed),
                _meta(settings, set="everyday", seed=seed),
                rows,
                summary,
            )
        )
        arc_rows = []
        for item in arc:
            context = f"Question: {item['question']}\nAnswer:"
            lp = {k: gen.continuation_logprob(context, f" {v}", adapter) for k, v in item["choices"].items()}
            pick = max(lp, key=lp.get)
            arc_rows.append(
                {
                    "id": item["id"],
                    "pick": pick,
                    "answer": item["answer"],
                    "passes": pick == item["answer"],
                    "logprobs": {k: round(v, 3) for k, v in lp.items()},
                }
            )
        arc_summary = {
            "n": len(arc_rows),
            "accuracy": round(sum(r["passes"] for r in arc_rows) / len(arc_rows), 4),
        }
        written.append(
            _write(
                run_name("arc_easy", "S3" if seed else "base", seed),
                _meta(
                    settings,
                    set="arc_easy",
                    seed=seed,
                    scoring="mean token log-probability of each option text (lm-eval style)",
                ),
                arc_rows,
                arc_summary,
            )
        )
        log(
            f"forgetting {seed or 'base':>4}  everyday {summary['pass_rate']:.2f}  ARC {arc_summary['accuracy']:.2f}"
        )
    return written


def run_benchmark(
    settings: Settings,
    seeds: list[int] | None = None,
    arms: list[str] | None = None,
    forgetting: bool = True,
    log=print,
    case_sets: bool = True,
) -> list[str]:
    seeds = seeds or SEEDS
    gen = load_generator(settings, seeds)
    written = run_case_sets(settings, gen, seeds, arms or list(ARMS), log) if case_sets else []
    if forgetting:
        written += run_forgetting(settings, gen, seeds, log)
    return written
