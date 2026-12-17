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
| Train LoRA adapters (one seed / all five) + training report | `uv run hybrid train --seed 42` / `uv run hybrid train --all-seeds` |
| Answer one question with one system (S0–S3) | `uv run hybrid ask "..." --system S3 --seed 42` |
| Real-model invariants on the given set (as in CI) | `uv run hybrid smoke --seed 42` |
| Benchmark: every system x set x seed, both thresholds, forgetting check (~15 min on MPS) | `uv run hybrid benchmark` |
| Rebuild benchmark.md, error_analysis.md, traces.html from run files | `uv run hybrid report` |
| LLM judge (Groq, cached in `reports/judge/`): check on owner labels, grade answers | `uv run hybrid judge` |
| Apply the frozen decision rule: C1-C4, bootstrap, McNemar, verdict | `uv run hybrid verdict` |
| Write `reports/evaluation_report.md` (the brief's decision report) | `uv run hybrid write-report` |
| After a policy edit: training rows quoting changed values (adapter needs retraining) | `uv run hybrid policy-check` |
| Draw the 20 answers the owner labels (feeds the judge check) | `uv run hybrid sample-labels` |
| Rebuild slides (HTML + PDF via Chrome) from `reports/` | `uv run python scripts/build_slides.py` |
| Freeze the eval sets (only after the owner's M1 approval) | `uv run hybrid freeze --yes` |
| Redraw the ARC-Easy sample (one-off, already done) | `uv run python scripts/sample_benchmark.py` |

No ports, no Docker. Qdrant will run in local in-memory mode, rebuilt by every command.

## When you are...

| When you are... | Rule | Open |
|---|---|---|
| touching `data/evaluation/` or `data/training/` | Frozen at M1: `eval.lock` is checked in CI and a Claude Code hook (`.claude/settings.json`) refuses edits. A change needs the owner's OK, a dated log entry and `hybrid freeze --yes` | `docs/decision-rule.md` |
| touching the evidence threshold | Chosen only by `hybrid calibrate` on `calibration.json` (widest-margin rule), saved in `reports/threshold.json`; never set by hand for reported results | `src/hybrid_support/retrieval_eval.py` |
| changing the prompt | `prompts.py` is shared by training and every arm; a change means retraining all seeds and re-running every arm | `src/hybrid_support/prompts.py` |
| scoring anything | Use `metrics.py` (rules rung); every rule has a unit test on hand-made answers. Terms: whole words, case-insensitive, `a\|b` = either | `src/hybrid_support/metrics.py` |
| starting a milestone | Read `docs/adlc/intent.md` and `plan.md`; one PR per milestone, squash-merged after CI is green | `docs/adlc/` |
| adding a CLI command or workflow | Add it to this file in the same PR; `tests/test_claude_md.py` fails otherwise | this file |
| choosing or changing a model (generator, embedder, judge) | The owner decides, asked explicitly with trade-offs; never inherit a default silently | `docs/decisions.md` |
| writing a number into README, docs or slides | It must come from saved results: README results block via `hybrid write-report` (drift test), slides via `scripts/build_slides.py`; never typed by hand | `reports/` |
| looking at the course reference | Read it to cross-check, never copy code from `solution/` | `solution/` (ignored) |
| making a choice with an alternative | Record choice, why, and what was not picked | `docs/decisions.md` |
| doing anything public (visibility, posting, publishing the adapter) | Ask the owner first | — |

## Workflows

| File | When | What |
|---|---|---|
| `ci.yml` | every push to main and every PR | `uv sync --locked`, ruff, pytest, CLI starts |
| `eval-smoke.yml` | PRs touching `src/`, `data/`, dependencies | real SmolLM2-135M on CPU: validate, train 1 epoch, `hybrid smoke` invariants (~5 min) |
| `policy-change.yml` | PRs touching `data/knowledge_base/`, or by hand (demo: counterfactual policies) | re-measure retrieval and threshold, `hybrid policy-check` lists training rows to update; job summary |
| `release.yml` | tag `v*` | tests, retrain adapter seed 42 on CPU, smoke, GitHub release with adapter, report, verdict |

Course conventions: `checkout@v6`, `setup-uv@v7` with uv 0.13.5, `permissions` and `timeout-minutes` on every job.

## Working rules

- Never commit `.env`, `artifacts/`, `storage/` or `solution/`.
- Squash-merge PRs so `main` stays one commit per change (portfolio history). The owner reviews results, not PRs.
- Every run, decision and surprise goes into `docs/adlc/log.md`.

## Status

- 2026-12-17: M0 merged. M1 gate passed: owner approved the decision rule; eval sets frozen in `eval.lock`.
- M2 (retrieval) merged: recall@3 = 1.0 on every set; threshold 0.47 from calibration.
- M3 (training, generation, arms, smoke CI) merged: 5 adapters, loss 1.60 -> 0.51, 0.34% trainable. Pre-registered model check: S1 0.15, S2 0.25, S3 0.275 on stress, so 135M stays.
- M4 (benchmark, traces, error analysis) merged: stress task score S0 0.00, S1 0.15, S2 0.25, S3 0.275 (seed range 0.23–0.33). Owner's 20 labels in `data/labels/owner_labels.json`.
- M5 merged: verdict **Reject** (C1 gain +0.025 < +0.10); hybrid beats baseline RAG by +0.125 on stress. Judge: 25 S3 stress answers ungraded (Groq 100 requests/day); re-run `hybrid judge` + `hybrid write-report`.
- M6 merged; `v1.0.0` released (private): adapter retrained in CI, report, verdict. `policy-change.yml` demo run flagged 7 of 16 training rows.
- 2026-12-17 owner decisions: story = deliberate small-model experiment; **no more models and no more benchmark runs** (360M and cloud baselines out of scope). Slides restyled as a consulting deck.
- Last step before going public: finish the judge on the ungraded answers (`hybrid judge`, Groq 100 requests/day), then `hybrid write-report` and `uv run python scripts/build_slides.py`, PR, then the owner makes the repo public.
- Open: deadline (Q1); adapter on Hugging Face Hub needs the owner's token and OK (Q6).
