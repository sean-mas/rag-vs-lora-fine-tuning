"""Command line: `uv run hybrid --help`.

Commands are added milestone by milestone; CLAUDE.md must name every one
(tests/test_claude_md.py checks this).
"""

import json

import click

from .config import load_settings


@click.group()
def main() -> None:
    """Hybrid RAG + LoRA support assistant and its benchmark."""


@main.command()
def config() -> None:
    """Show the resolved settings (defaults, .env overrides, pinned revisions)."""
    click.echo(json.dumps(load_settings().as_dict(), indent=2))


@main.command()
def validate() -> None:
    """Check data contracts, eval/training separation and the eval.lock freeze."""
    from .datasets import validate as run_validation

    rep = run_validation()
    click.echo("Records: " + ", ".join(f"{k} {v}" for k, v in rep.counts.items()))
    for w in rep.warnings:
        click.echo(f"warning  {w}")
    for e in rep.errors:
        click.echo(f"ERROR    {e}")
    click.echo("OK" if rep.ok else f"{len(rep.errors)} error(s)")
    raise SystemExit(0 if rep.ok else 1)


@main.command()
def index() -> None:
    """Build the Qdrant index from the policies and show chunk counts and one sample chunk."""
    from collections import Counter

    from .retrieval import Retriever

    r = Retriever(load_settings())
    click.echo(f"Embedding model: {r.embedder.name} ({r.embedder.dim} dims)")
    click.echo("Vector store: Qdrant local mode (in memory), cosine distance\n")
    for doc, n in sorted(Counter(c.document_id for c in r.chunks).items()):
        click.echo(f"  {doc:<20} {n} chunk(s)")
    click.echo(f"  {'total':<20} {len(r.chunks)}\n")
    point = r.db.retrieve("policies", ids=[0], with_payload=True)[0]
    click.echo("Sample chunk as stored in Qdrant: " + json.dumps(point.payload, indent=1))


@main.command()
def calibrate() -> None:
    """Measure retrieval on every set, choose the threshold on calibration.json, write the reports."""
    from .datasets import validate as run_validation
    from .retrieval import Retriever
    from .retrieval_eval import counterfactual_kb, run_all, save_threshold
    from .retrieval_report import write_reports

    settings = load_settings()
    retriever = Retriever(settings)
    cf = Retriever(settings, kb_dir=counterfactual_kb(), embedder=retriever.embedder)
    result = run_all(retriever, cf)
    save_threshold(result["threshold"], settings.embedding_model, settings.top_k)
    for path in write_reports(result, retriever, run_validation()):
        click.echo(f"wrote {path}")
    t = result["threshold"]
    click.echo(f"Threshold {t['threshold']} (calibration accuracy {t['calibration_accuracy']})")
    for name, m in result["summary"].items():
        click.echo(
            f"  {name:<15} recall@k {m['recall_at_k']}  MRR {m['mrr']}  gate accuracy {m['gate_accuracy']}"
        )


@main.command()
@click.argument("question")
def search(question: str) -> None:
    """Show what the shared retriever returns for one question, and whether the gate passes it."""
    from .retrieval import Retriever

    settings = load_settings()
    r = Retriever(settings).retrieve(question)
    for h in r.hits:
        click.echo(f"{h.rank}. {h.score:.3f}  [{h.chunk.document_id}] {h.chunk.text[:100]}")
    verdict = "ABSTAIN (below threshold)" if r.abstained else "pass to the generator"
    click.echo(f"Top score {r.top_score:.3f} vs threshold {settings.min_score}: {verdict}")


@main.command()
@click.option("--seed", type=int, default=None, help="One seed (default: RANDOM_SEED).")
@click.option("--all-seeds", is_flag=True, help="Train the five benchmark seeds.")
@click.option("--epochs", type=int, default=None, help="Override TRAIN_EPOCHS (the CI smoke test uses 1).")
def train(seed: int | None, all_seeds: bool, epochs: int | None) -> None:
    """Train LoRA adapter(s) locally with PEFT; save each to artifacts/adapters/seed-<n>/."""
    from .training import SEEDS
    from .training import train as run_training

    settings = load_settings()
    for s in SEEDS if all_seeds else [seed if seed is not None else settings.random_seed]:
        summary = run_training(settings, s, epochs=epochs, log=click.echo)
        click.echo(
            f"seed {s}: loss {summary.loss_per_epoch[0]} -> {summary.loss_per_epoch[-1]}, "
            f"{summary.trainable_parameters:,} of {summary.total_parameters:,} parameters trainable "
            f"({summary.trainable_share:.3%}), {summary.seconds}s on {summary.device}, saved to {summary.adapter_path}"
        )
    from .training_report import write_training_report

    for path in write_training_report():
        click.echo(f"wrote {path}")


@main.command()
@click.argument("question")
@click.option("--system", "arm", default="S3", type=click.Choice(["S0", "S1", "S2", "S3"]), show_default=True)
@click.option("--seed", type=int, default=42, show_default=True, help="Which adapter S3 loads.")
def ask(question: str, arm: str, seed: int) -> None:
    """Answer one question with one system; shows evidence, status and the raw answer."""
    from .generation import Generator
    from .pipeline import ARMS, answer
    from .retrieval import Retriever
    from .training import adapter_dir

    settings = load_settings()
    adapters = {}
    if ARMS[arm]["adapter"]:
        path = adapter_dir(settings, seed)
        if not path.exists():
            raise click.ClickException(
                f"No adapter at {path}: run `uv run hybrid train --seed {seed}` first."
            )
        adapters = {f"seed-{seed}": str(path)}
    gen = Generator(settings, adapters)
    a = answer(question, arm, Retriever(settings), gen, adapter=next(iter(adapters), None))
    click.echo(f"{arm} ({ARMS[arm]['label']})  status: {a.status} ({a.reason})")
    if a.top_score is not None:
        click.echo(f"retrieved: {', '.join(a.retrieved_chunks)}  top score {a.top_score:.3f}")
    click.echo(f"\n{a.answer or '(no generation: retrieval abstained)'}")


@main.command()
@click.option("--seed", type=int, default=42, show_default=True)
def smoke(seed: int) -> None:
    """CI regression invariants with the real model: statuses, citation gate, shared evidence, adapter active."""
    from .smoke import run_smoke
    from .training import adapter_dir

    settings = load_settings()
    failures, rows = run_smoke(settings, str(adapter_dir(settings, seed)))
    counts = {}
    for r in rows:
        counts.setdefault(r["arm"], {}).setdefault(r["status"], 0)
        counts[r["arm"]][r["status"]] += 1
    click.echo(f"{len(rows)} answers on the given set: {counts}")
    for f in failures:
        click.echo(f"FAIL {f}")
    if failures:
        raise SystemExit(1)
    click.echo("All invariants hold.")


@main.command()
@click.option("--seeds", default=None, help="Comma-separated adapter seeds (default: all five).")
@click.option("--arms", default=None, help="Comma-separated arms, e.g. S1,S3 (default: S0-S3).")
@click.option("--no-forgetting", is_flag=True, help="Skip the everyday + ARC-Easy forgetting check.")
@click.option("--forgetting-only", is_flag=True, help="Run only the forgetting check.")
def benchmark(seeds: str | None, arms: str | None, no_forgetting: bool, forgetting_only: bool) -> None:
    """Run every system on every eval set; write reports/runs/*.json (at the verdict and what-if thresholds)."""
    from .benchmark import run_benchmark

    paths = run_benchmark(
        load_settings(),
        seeds=[int(s) for s in seeds.split(",")] if seeds else None,
        arms=arms.split(",") if arms else None,
        forgetting=not no_forgetting,
        log=click.echo,
        case_sets=not forgetting_only,
    )
    click.echo(f"wrote {len(paths)} run files to reports/runs/")


@main.command()
def report() -> None:
    """Rebuild benchmark.md, error_analysis.md and traces.html from reports/runs/*.json (no model needed)."""
    from .benchmark_report import write_benchmark_report

    paths = write_benchmark_report()
    if not paths:
        raise click.ClickException("No run files in reports/runs/: run `uv run hybrid benchmark` first.")
    for path in paths:
        click.echo(f"wrote {path}")


@main.command("judge")
@click.option("--check-only", is_flag=True, help="Only compare the judge with the owner's 20 labels.")
def judge_cmd(check_only: bool) -> None:
    """LLM judge (Groq, cached): check it on the owner's labels, then grade every gate-passed answer."""
    from .judge_eval import check_against_owner, grade_runs

    c = check_against_owner(log=click.echo)
    click.echo(f"Judge vs owner on {c['n']} answers ({c['judge_model']}):")
    for k in ["supported", "correct"]:
        click.echo(f"  {k:<10} agree {c[k]['agree']}/{c['n']}  kappa {c[k]['kappa']}")
    r = c["rules_vs_owner_correct"]
    click.echo(f"  rule-based pass vs owner 'correct': agree {r['agree']}/{c['n']}  kappa {r['kappa']}")
    if check_only:
        return
    runs = grade_runs(log=click.echo)
    click.echo(f"graded {len(runs)} runs -> reports/judge/scores.json")


@main.command()
def verdict() -> None:
    """Apply the frozen decision rule to the run files: C1-C4, bootstrap, McNemar, Keep/Revise/Reject."""
    from .verdict import decide

    r = decide()
    for name, c in r["conditions"].items():
        click.echo(
            f"{name} {'holds' if c['holds'] else 'FAILS'}  "
            + json.dumps(
                {
                    k: v
                    for k, v in c.items()
                    if k not in ("holds", "s3_seeds", "mcnemar", "everyday", "arc_easy")
                }
            )
        )
    click.echo(f"\nVerdict: {r['verdict']}" + (f" ({r['note']})" if r["note"] else ""))


@main.command("write-report")
def write_report() -> None:
    """Write reports/evaluation_report.md (the brief's decision report) from saved results only."""
    from .evaluation_report import update_readme, write_evaluation_report

    click.echo(f"wrote {write_evaluation_report()}")
    if update_readme():
        click.echo("updated the results block in README.md")


@main.command("policy-check")
@click.option("--kb", "kb_dir", default=None, help="Policy folder to check (default: data/knowledge_base).")
@click.option("--strict", is_flag=True, help="Exit 1 when training rows are stale.")
def policy_check(kb_dir: str | None, strict: bool) -> None:
    """After a policy change: which training rows (and so the adapter) quote values that changed?"""
    from pathlib import Path

    from .config import KB_DIR
    from .policy_check import stale_training_rows

    rows = stale_training_rows(Path(kb_dir) if kb_dir else KB_DIR)
    if not rows:
        click.echo(
            "Retrieval is current and no training example quotes a changed value: the adapter is up to date."
        )
        return
    ids = sorted({r["id"] for r in rows})
    click.echo(
        f"{len(ids)} training examples quote policy values that changed. Retrieval already uses the new text;"
    )
    click.echo("the adapter was trained on the old one: update these rows, retrain, re-run the benchmark.\n")
    for r in rows:
        click.echo(f"  {r['id']:<24} [{r['source']}] {r['why']}: {r['sentence']}")
    if strict:
        raise SystemExit(1)


@main.command("sample-labels")
def sample_labels() -> None:
    """Draw the 20 answers the owner labels by hand (data/labels/answers_to_label.json)."""
    from collections import Counter

    from .labeling import SAMPLE_FILE, write_sample

    items = write_sample()
    click.echo(f"wrote {len(items)} items to {SAMPLE_FILE.relative_to(SAMPLE_FILE.parents[2])}")
    click.echo(f"by system: {dict(Counter(i['arm'] for i in items))}")
    click.echo(f"by set: {dict(Counter(i['set'] for i in items))}")
    click.echo(f"rule-based pass: {sum(i['rule_passes'] for i in items)} of {len(items)}")


@main.command()
@click.option("--yes", is_flag=True, help="Confirm the owner approved the eval sets.")
def freeze(yes: bool) -> None:
    """Write data/evaluation/eval.lock (SHA-256 per file). Only after the owner's M1 approval."""
    from .datasets import write_lock

    if not yes:
        raise click.UsageError("Freezing needs the owner's approval: rerun with --yes.")
    hashes = write_lock()
    click.echo(f"Froze {len(hashes)} files in data/evaluation/eval.lock")
