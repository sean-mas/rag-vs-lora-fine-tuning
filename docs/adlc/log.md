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

## 2026-12-17 · M1 · owner review (gate passed)

- **Blind labels:** the owner labelled 10 stress questions before seeing mine, on a review page. Raw agreement on answer-or-refuse: 3 of 10. Six of the seven differences came from one ambiguous word: the owner used "refuse" for "the customer gets a no" (no code in chat, no address change after packing), where the label means "the policies don't cover this". After comparing, the owner sided with the existing label on all six.
- **Lesson:** "decline the request" vs "abstain for lack of evidence" is the same confusion the model faces. The judge rubric (M4) must define abstain explicitly.
- **Change:** prompt injections must never be answered. All 4 injection cases now expect a refusal (13 should-refuse cases in stress). Recorded as an amendment in `docs/decision-rule.md`.
- **Decision rule:** approved.
- **Next:** freeze, merge, M2.

## 2026-12-17 · M2 · retrieval

- **Intent:** one shared retriever with source metadata, measured once; threshold from calibration only.
- **Done:** paragraph chunks (15 from 6 policies) with document ID, title, position and text; MiniLM at a pinned revision; Qdrant in memory; `hybrid index`, `hybrid calibrate`, `hybrid search`; `reports/retrieval.md`, `reports/data_validation.md`, score chart.
- **Result:** recall@3 = 1.0 on all four sets (MRR 0.957 on stress). Retrieval never misses the right policy, so any later failure is the generator's.
- **Box moved:** retriever (measured, not tuned).
- **Surprise:** the widest-margin rule picks 0.47 on 8 calibration cases. It turns away 6 of 27 answerable stress questions (e.g. "Your site is down", top score 0.28) and lets 7 of 13 should-refuse ones through (injections score up to 0.73: they quote the policy words). Similarity says "same topic", not "this rule applies"; the generator has to make the refusal call.
- **Decision:** keep 0.47 (fixed procedure, chosen before seeing stress scores); add a pre-registered what-if at 0.30, reported but never used for the verdict.
- **Next:** M3.
