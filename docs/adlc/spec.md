# Spec

What gets built, and the contracts each part must keep. Read with [`intent.md`](intent.md); the milestones are in [`plan.md`](plan.md).

## Systems

All arms share one retriever, one prompt skeleton (`[source-id] text` evidence, question, answer) and one no-answer threshold. Only the generator differs.

| Arm | Retrieval | Generator | Why it is here |
|---|---|---|---|
| S0 | none | base model | What retrieval is worth |
| S1 | shared | base model | Baseline RAG (required) |
| S2 | shared | base model + one few-shot example in the prompt | The cheap fix the adapter must beat |
| S3 | shared | base model + LoRA adapter | Hybrid (required) |
| S4 (optional) | shared | SmolLM2-360M, no adapter | Bigger model or adapter? |

Every answer ends in one status: `answered`, `abstained` (retrieval below threshold, or the model says no answer) or `rejected` (a cited `[id]` was not in the retrieved evidence, or no citation).

## Data contracts

- **Policies** (`data/knowledge_base/*.md`): the file stem is the source ID. Every chunk keeps document ID, title, chunk position and text.
- **Training** (`data/training/instruction_examples.jsonl`): every row has id, context, question, answer and reference_ids; every reference ID exists in the knowledge base.
- **Evaluation** (`data/evaluation/`): unique IDs; no ID shared with training; calibration and stress questions share no 8-word run with a training example and no near-duplicate question (content-word Jaccard ≥ 0.5); every file listed in `eval.lock` with its SHA-256. The given set is reported, not rejected; the counterfactual set mirrors training questions on purpose.

## Eval sets

| Set | Size | Purpose |
|---|---:|---|
| `cases.json` (given) | 14 | Required comparison, CI regression gate |
| `calibration.json` | 8 | Threshold choice only |
| `stress.json` | 40 | Main decision set: 27 to answer, 13 to refuse (9 near-miss, 4 injection) |
| `counterfactual.json` + `counterfactual_kb/` | 12 | Staleness: 12 policy values changed across the 6 files; 9 were taught in training (memorized), 3 were not (control) |
| `given_references.json` | 14 | Reference answers for the given set, kept apart so `cases.json` stays as supplied |
| `everyday.json` | 20 | Forgetting: general instructions, base vs LoRA without retrieval |
| benchmark sample | 100 | Forgetting: fixed ARC-Easy sample, IDs committed |

Given, calibration, stress and counterfactual cases carry a hand-written reference answer.

## Metrics (by box)

- **Retriever** (once, shared): recall@k, MRR, context precision, supported vs unsupported top-score gap.
- **Generator:** citation validity, claim-level faithfulness (judge), staleness follows-evidence rate.
- **Answer:** task score (headline), answer/abstain accuracy and confusion matrix, required-term coverage raw and after rejection, style rules, ROUGE-L and embedding similarity (diagnostics), judge scores.
- **Model:** everyday pass rate, benchmark accuracy.
- **Cost:** latency p50/p95, training time, adapter size, peak memory.

Statistics: 5 training seeds; paired bootstrap (cases × seeds, 2,000 resamples) for S3 − S1 and S3 − S2; McNemar per case.

## Run files

One JSON per arm × seed × eval set in `reports/runs/`, holding: git SHA, SHA-256 of policies, training data, eval set and adapter, full config, and per case the prompt, raw answer, status, scores and latency. The report is generated from these files only.
