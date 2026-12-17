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

No ports, no Docker. Qdrant will run in local in-memory mode, rebuilt by every command.

## When you are...

| When you are... | Rule | Open |
|---|---|---|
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

- 2026-12-17: M0 (repo, package skeleton, CI, ADLC docs) in progress.
- Next: M1, the eval contract, frozen before any model runs. Owner gate: label 10 stress questions and approve the decision rule.
- Open: deadline (Q1), Hugging Face token for publishing the adapter (Q6, needed at M6).
