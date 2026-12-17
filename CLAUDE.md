# CLAUDE.md

Hybrid RAG + LoRA support assistant (repo `sean-mas/rag-vs-lora-fine-tuning`, private until the owner says otherwise). Spiced MLE course, fine-tuning + RAG project, Northstar support data. Question: does a LoRA adapter beat a prompt fix on the same retriever, and does it go stale when a policy changes? Own package in `src/hybrid_support/`. The course's reference `solution/` sits in the working folder but is git-ignored: a cross-check only, never copied in.

Precedence: the owner's words in the current session > this file > `~/.claude/CLAUDE.md`.

## Commands

| What | Command |
|---|---|
| Install | `uv sync` |
| Tests (fast: no model downloads, no API keys) | `uv run pytest` |
| Lint and format | `uv run ruff format . && uv run ruff check .` |
| Show resolved settings | `uv run hybrid config` |
| Check data contracts, contamination and the freeze | `uv run hybrid validate` |
| Build the index, show chunks and a stored sample | `uv run hybrid index` |
| Retrieval metrics on all sets, threshold from calibration, retrieval + data reports | `uv run hybrid calibrate` |
| What the retriever returns for one question | `uv run hybrid search "..."` |
| Freeze the eval sets (only after the owner's M1 approval) | `uv run hybrid freeze --yes` |
| Redraw the ARC-Easy sample (one-off, already done) | `uv run python scripts/sample_benchmark.py` |

No ports, no Docker. Qdrant will run in local in-memory mode, rebuilt by every command.

## When you are...

| When you are... | Rule | Open |
|---|---|---|
| touching `data/evaluation/` or `data/training/` | Frozen at M1: `eval.lock` is checked in CI and a Claude Code hook (`.claude/settings.json`) refuses edits. A change needs the owner's OK, a dated log entry and `hybrid freeze --yes` | `docs/decision-rule.md` |
| touching the evidence threshold | Chosen only by `hybrid calibrate` on `calibration.json` (widest-margin rule), saved in `reports/threshold.json`; never set by hand for reported results | `src/hybrid_support/retrieval_eval.py` |
| scoring anything | Use `metrics.py` (rules rung); every rule has a unit test on hand-made answers. Terms: whole words, case-insensitive, `a\|b` = either | `src/hybrid_support/metrics.py` |
| starting a milestone | Read `docs/adlc/intent.md` and `plan.md`; one PR per milestone, squash-merged after CI is green | `docs/adlc/` |
| adding a CLI command or workflow | Add it to this file in the same PR; `tests/test_claude_md.py` fails otherwise | this file |
| writing a number into README, docs or slides | It must come from `reports/runs/*.json` via the report command, never typed by hand | `reports/` |
| looking at the course reference | Read it to cross-check, never copy code from `solution/` | `solution/` (ignored) |
| making a choice with an alternative | Record choice, why, and what was not picked | `docs/decisions.md` |
| doing anything public (visibility, posting, publishing the adapter) | Ask the owner first | — |

## Workflows

| File | When | What |
|---|---|---|
| `ci.yml` | every push to main and every PR | `uv sync --locked`, ruff, pytest, CLI starts |

Course conventions: `checkout@v6`, `setup-uv@v7` with uv 0.13.5, `permissions` and `timeout-minutes` on every job.

## Working rules

- Never commit `.env`, `artifacts/`, `storage/` or `solution/`.
- Squash-merge PRs so `main` stays one commit per change (portfolio history). The owner reviews results, not PRs.
- Every run, decision and surprise goes into `docs/adlc/log.md`.

## Status

- 2026-12-17: M0 merged. M1 gate passed: owner approved the decision rule; eval sets frozen in `eval.lock`.
- M2 (retrieval) on branch `m2-retrieval`: recall@3 = 1.0 on every set; threshold 0.47 from calibration.
- Next: M3 (LoRA training, 5 seeds, eval-smoke.yml).
- Open: deadline (Q1), Hugging Face token for publishing the adapter (Q6, needed at M6).
