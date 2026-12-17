# Log

Append-only. One entry per run, decision or surprise: date, milestone, what was intended, what happened, which box moved (retriever, generator, answer, model), next step.

## 2026-12-17 · M0 · repo and skeleton

- **Intent:** own repo from the course template, package skeleton, CI, ADLC files.
- **Done:** private repo `sean-mas/rag-vs-lora-fine-tuning`; first commit holds the brief, data and locked environment, without the course reference solution. Package `hybrid_support`, CLI `hybrid config`, ruff, CI.
- **Box moved:** none (no model yet).
- **Next:** M1, the eval contract.

## 2026-12-17 · M0 · merged

- CI green on PR #1, squash-merged.

## 2026-12-17 · M1 · eval contract drafted

- **Intent:** freeze what counts as success before any model runs.
- **Done:** calibration (8), stress (40), counterfactual (12, with a changed-policy copy), everyday (20), ARC-Easy sample (100), reference answers for the given set; `hybrid validate` and `hybrid freeze`; scoring rules in `metrics.py` with unit tests; frozen-data hook; draft `docs/decision-rule.md`.
- **Surprise:** two given cases nearly repeat training examples (`eval-annual-refund`, `eval-standard-shipping`). Reported, not removed. One draft stress question was too close to `train-incident-02` and was rephrased.
- **Box moved:** none yet.
- **Next:** owner gate (`docs/m1-review.md`), then `hybrid freeze --yes` and merge.
