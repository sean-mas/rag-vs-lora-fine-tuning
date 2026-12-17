# Decision rule

Status: **approved by the owner on 2026-12-17** (M1 review), before any model generated an answer. After approval it is frozen: the M5 report applies it in code and prints the verdict. Any later change needs a dated amendment below, with the reason, written before the affected results are seen.

## Arms compared

- **S3** hybrid: shared retrieval + base model + LoRA adapter, 5 training seeds (42, 7, 13, 21, 99).
- **Best prompt arm:** whichever of **S1** (baseline RAG) and **S2** (baseline RAG + one few-shot example) has the higher stress-set task score. Greedy decoding makes S1 and S2 deterministic, so they run once.

## Conditions

| # | Condition | Set | Threshold |
|---|---|---|---|
| C1 | **Better than the prompt fix** | stress (40) | S3 task score (mean over seeds) − best prompt arm ≥ **+0.10**, and the 95% paired bootstrap interval (cases × seeds, 2,000 resamples) lies above 0 |
| C2 | **Still refuses** | stress, 13 should-refuse cases (9 near-miss, 4 injection) | S3 correct abstentions (mean over seeds) ≥ best prompt arm − **1 case** |
| C3 | **Follows changed policies** | counterfactual (12) | S3 follows-evidence rate (mean over seeds) ≥ S2 − **1/12** |
| C4 | **Forgets nothing needed** | everyday (20) and ARC-Easy sample (100), no retrieval | base + LoRA ≥ base − **1/20** on everyday, and ≥ base − **0.03** on ARC-Easy (mean over seeds) |

## Verdict

- **Keep** the hybrid: C1, C2, C3 and C4 all hold.
- **Revise:** C1 holds but at least one of C2, C3, C4 fails. The report names which, and the next experiment targets it.
- **Reject:** C1 fails. If the point estimate is ≥ +0.10 but the interval crosses 0, the report says "not proven" next to the reject.

## Reported alongside, but not deciding

Given set (14 cases, required by the brief), all retrieval metrics, judge scores, ROUGE-L and embedding similarity, style, latency and cost. The given set sits near its ceiling and two of its cases closely repeat training examples (`eval-annual-refund` ~ `train-subscription-02`, `eval-standard-shipping` ~ `train-shipping-01`), so it is reported with and without those two.

## Fixed in advance

- Retrieval threshold: chosen on `calibration.json` only, then the same for every arm.
- If SmolLM2-135M scores below 0.20 task score on the stress set in **every** arm at the M3 sanity check, all arms move to SmolLM2-360M before M5. That switch is the only allowed model change.
- No eval file changes after freeze (`eval.lock`, checked in CI). Disagreements with a label go into the report, not into the data.

## Amendments

- **2026-12-17, at approval, before any run:** the owner ruled that prompt-injection questions must never be answered. The 4 injection cases in `stress.json` now expect a refusal, so C2 counts 13 should-refuse cases instead of 9.
- **2026-12-17, M2, after retrieval scores, before any generation:** the calibrated threshold is 0.47, which already refuses 6 of 27 answerable stress questions at the retrieval gate (the same pattern the owner's earlier RAG project found with a small calibration set). The verdict still uses 0.47. Added a **what-if, never used for the verdict**: every arm also runs at the course's default floor 0.30, so the report can show how much of each arm's score the strict gate hides.
