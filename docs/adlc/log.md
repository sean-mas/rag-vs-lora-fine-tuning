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

## 2026-12-17 · M3 · LoRA training and the model check

- **Intent:** a real local LoRA loop, 5 seeds, adapters saved apart from the base model, a reload command, a real-model smoke test in CI.
- **Done:** PEFT LoRA on `q_proj`, `v_proj` (rank 8, alpha 16, dropout 0.05), AdamW lr 2e-4, 8 epochs, loss on answer tokens only. 460,800 of 134,975,808 parameters trainable (0.34%). About 10 s per seed on MPS. Loss 1.60 -> 0.51 on every seed (seeds barely differ in loss). `hybrid ask` reloads an adapter; `hybrid smoke` + `eval-smoke.yml` check invariants on CPU.
- **Pre-registered model check (decision rule):** stress task score with seed 42 at threshold 0.47: S1 0.150, S2 0.250, S3 0.275. Not every arm is below 0.20, so the rule keeps SmolLM2-135M. Recorded before the benchmark.
- **What the 135M model does:** S1 loses 26 of 40 stress answers to the citation gate (no citation or wrong format), S2 12, S3 8. On the given set S1 has 12 of 14 rejected, matching the course reference. Content is often wrong even when the format is right (S3: "Express shipping usually takes three to five business days").
- **Known fragility:** the abstain check matches "escalate for manual review"; one S3 answer wrote "The approved material is sufficient. Escalate for manual review." and counted as a refusal. Left unchanged (changing scoring after seeing outputs would be tuning); flagged for the failure analysis.
- **Box moved:** generator (format), model (unmeasured until M5).
- **Next:** M4.

## 2026-12-17 · M4 · benchmark, traces, error analysis

- **Intent:** every system on every set through one interface; one run file per run; every number traceable to answers.
- **Done:** `hybrid benchmark` (60 run files: 3 sets x S0, S1, S2, S3 x 5 seeds x 2 thresholds, plus the forgetting check), `hybrid report` (benchmark.md, error_analysis.md, traces.html), `hybrid sample-labels`.
- **Result (rule-based, verdict threshold 0.47):** stress task score S0 0.000, S1 0.150, S2 0.250, S3 0.275 (seeds 0.23–0.33). Given set S3 0.43 vs S2 0.21. Counterfactual follows-evidence S2 0.25, S3 0.48; no system repeated an old trained value.
- **Why S1 is so low:** 26 of 40 stress answers lose the citation, so the gate rejects them. The adapter's clearest effect is format (citations), not knowledge.
- **Measurement bug fixed before any verdict:** ARC-Easy was scored by the next-token letter. The 135M model picked "B" half the time (0.20, below chance), and 4 items use 1–4 labels the letter scorer could never match. Switched to the lm-eval method: score each option's text by mean token log-probability, using each item's own labels. Base 0.55, adapters 0.55–0.57. Changed because the old method had no power to detect forgetting, not because of what it showed about the adapter (both methods show no drop).
- **Labels:** 40 answers drawn (seed 2026) from the gate-passed answers: S1 2 (all it had), S2 19, S3 19; 18 pass the rules, 22 fail. Systems hidden from the labeler. Split 20 tune / 20 held out for the judge.
- **Owner gate:** label the 40 answers on the "M4 answer labels" page.

## 2026-12-17 · Scope decision (owner)

- **Question from the owner:** is this beyond the brief? Yes: the brief asks for baseline RAG vs RAG + LoRA on the given cases with rule-based metrics; an LLM judge is optional ("if you add an LLM-based judge").
- **Decision:** keep the judge but shrink the hand labels from 40 (20 tune / 20 held out) to 20, used once to check the judge. No tuning half: the judge prompt is written from the rubric before seeing the labels. Weaker evidence about the judge, half the owner's time. Rule-based scores stay the verdict's basis; the judge is reported as a separate metric, as the brief asks.

## 2026-12-17 · M5 · judge, statistics, verdict

- **Judge:** `openai/gpt-oss-120b` (Groq free tier), prompt fixed from the labeling rubric before reading the labels. Against the owner's 20 labels: supported 13/20 (kappa 0.34), correct 12/20 (kappa 0.26); the rule-based pass also agrees 12/20 (kappa 0.20). Most disagreements are half-right answers (right first sentence, invented next step). On L06 and L19 the owner label contradicts the evidence; labels kept as given.
- **Judge on all answers:** stopped at the free tier's 100 requests/day for gpt-oss-120b (my notes said 1,000). 25 answers from S3 seeds 7, 21, 42, 99 on the stress set are ungraded; the report counts only fully graded runs and says so. `uv run hybrid judge` resumes from the cache.
- **Verdict (rule applied in code):** **Reject** (gain below +0.10). C1 gain +0.025 vs required +0.10, CI -0.075 to +0.120. C2, C3, C4 hold.
- **The brief's comparison:** hybrid beats baseline RAG by +0.125 on stress (CI +0.040 to +0.230) and +0.286 on the given cases. So: better than doing nothing, not better enough than one worked example in the prompt.
- **Surprise:** the judge sees a larger hybrid advantage than the rules (given cases 0.34 vs 0.14 for S2): S2's answers often have the right words and a citation but the wrong outcome.
- **Done:** `hybrid judge`, `hybrid verdict`, `hybrid write-report` -> `reports/evaluation_report.md` (the brief's decision report).
- **Next:** M6 (README, slides, release); optional 360M extra comparison; finish the judge on the remaining 25 answers.

## 2026-12-17 · M6 · README, slides, workflows

- **Done:** README rewritten for a reader who never saw the course: result first, what the numbers mean, how it works (diagram), how the evaluation works, shortcomings, quick start, CI/CD, ADLC. Its results block is generated by `hybrid write-report` and a test fails if it drifts. Slides (10) generated from `reports/` by `scripts/build_slides.py`.
- **New check:** `hybrid policy-check` compares the values quoted by training examples with the current policies. Exact matching failed (training contexts paraphrase the policies: 19 false alarms on unchanged policies), so it matches each quoted sentence to its closest policy sentence and compares numbers. Unchanged policies: 0 flags; the counterfactual copy: 7 of 16 examples.
- **Workflows:** `policy-change.yml` (on policy edits or by hand: re-measure retrieval, list stale training rows in the job summary), `release.yml` (on a tag: retrain the adapter on CPU from the repo alone, smoke-test it, attach it with the report to a GitHub release).

## 2026-12-17 · M7 · Portfolio finish

- **Story:** reframed as a deliberate small-model experiment (decision #19). README headline, models table and shortcomings rewritten; the generated results block now leads with "fine-tuning clearly helps a tiny model, but a one-line prompt fix gets almost as far".
- **Slides:** rebuilt as a strategy-consulting deck (12 slides: executive summary, takeaway titles, source lines), navy and grey; the results chart uses the same palette. A new slide breaks down where the adapter fails, computed from the run files.
- **Public-readiness check:** no secrets, tokens, local paths or `solution/` anywhere in git history; licence now credits neuefische GmbH for the course material and AllenAI (CC BY-SA 4.0) for the ARC sample.
- **Lesson:** the generator was inherited from the course default without an explicit owner decision. New CLAUDE.md rule: the owner picks every model.
- **Independent portfolio review** (fresh reviewer, read-only): fixed inconsistent ungraded counts, a stale "40 labels" note, the "every failure is the generator's" overstatement, two untested claims about model size (now marked "not tested here"), the privacy claim (the optional judge sends answers to Groq), an unmarked cut in a quoted answer, stale M5 wording and an unlabeled table in `benchmark.md`, and the package version (now 1.0.0). README now leads with a one-line verdict and shows a real answer from the run files.

## 2026-12-18 · M8 · Judge complete, v1.1.0

- **Judge:** the last 28 answers graded after the Groq daily limit reset; every run is now complete. On the stress set the judge scores the prompt fix 0.175 and the adapter 0.255 (mean of 5 seeds), a wider gap than the rules (0.250 vs 0.275). The verdict stays Reject: the decision rule was pre-registered on the rule-based task score, and the judge agrees with the owner's labels no better than the rules do (12 of 20).
- **Owner decisions:** keep the commit email visible; no history rewrite.
- **Release:** v1.1.0 with the complete report.
- **Public:** the owner checked the final state and made the repo public on 2026-12-18.
