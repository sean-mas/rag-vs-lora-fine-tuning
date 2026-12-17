# Plan

The visual version is [`plan.html`](plan.html) (open it in a browser). Each milestone is one PR, squash-merged after green CI. **Gates** need the owner's sign-off before the next milestone starts.

| # | Milestone | Days | Owner checkpoint |
|---|---|---:|---|
| M0 | Repo, package skeleton, CI, CLAUDE.md, ADLC docs | 0.5 | CI badge green |
| M1 | **Gate.** Eval contract frozen before any model: calibration, stress, counterfactual and everyday sets with reference answers; benchmark sample; decision rule; contamination test; `eval.lock` + hook | 1.5 | Label 10 stress questions blind, then approve the decision rule |
| M2 | Data validation, chunking, Qdrant, retrieval metrics, threshold from calibration | 1 | `reports/retrieval.md`: IDs survive, recall@3 near 1.0 |
| M3 | LoRA training, 5 seeds, reload command, eval-smoke.yml | 1 | Loss curves; run one `hybrid ask` yourself |
| M4 | S0–S3 behind one interface, citation validator, trace page, error analysis; judge prompt tuned on 20 labels | 1 | Hand-label 40 answers |
| M5 | **Gate.** Full benchmark × 5 seeds, forgetting check, statistics, verdict from the rule | 1.5 | Scoreboard matches the traces; verdict follows the rule |
| M6 | Report, README, slides, release.yml, policy-change.yml demo, ADLC section | 2 | Fresh-clone run; going public is your call |

## Decisions taken at kick-off (2026-12-17)

The owner approved the plan and the default picks:

| Q | Decision |
|---|---|
| Q1 deadline | Not given yet; plan sized at about 8.5 working days |
| Q2 repo name | `rag-vs-lora-fine-tuning` |
| Q3 code base | Own package; retrieval ideas carried over from `rag-support-assistant`, course reference only as a cross-check |
| Q4 arms | S0–S3, plus S4 (360M base) if time allows |
| Q5 judge | Groq free tier, a different model family than the generator, validated on the owner's labels |
| Q6 adapter home | Hugging Face Hub with a model card, private until the owner decides (needs a free HF token) |
