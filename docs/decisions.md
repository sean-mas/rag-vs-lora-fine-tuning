# Decisions

Each choice, why, and what was not picked. Numbers come from `reports/` once they exist.

### 1. Own package instead of extending the course reference
The course ships a runnable reference solution. Building `src/hybrid_support/` from scratch means every line can be explained in the talk, and the reference stays an independent cross-check. It is git-ignored so no course code enters the history.
*Not picked:* forking the reference (faster, but not my design, and it hides the decisions).

### 2. A clean first commit instead of "Use this template"
GitHub's template button copies the reference solution into the first commit. Starting from an orphan branch with only the brief, data and lock file keeps course code out of the history, which matters once the repo is public.
*Not picked:* the template button, then a history rewrite before going public.

### 3. A few-shot prompt control arm (S2)
The course reference shows baseline RAG losing 12 of 14 answers to citation-format errors, which the adapter mostly fixes. A format problem may be fixable with one example in the prompt. Without S2, an adapter win can't be told apart from a format fix. The lecture calls this the "fine-tuning-style baseline".
*Not picked:* comparing only S1 and S3, as the brief requires.

### 4. ADLC files as the project's paper trail
`docs/adlc/` holds intent, spec, plan and an append-only log, so each stage leaves a versioned file the next stage reads. The two human gates (eval contract, verdict) stay human; the rest is agent work checked by CI.
*Not picked:* a single README plan section (it would mix the goal, the contracts and the history).

### 5. Hand-written stress and counterfactual sets, checked for contamination
The given 14 cases sit near the ceiling (the course reference scores 1.00 on retrieval) and two of them closely repeat training examples: `eval-annual-refund` asks the same 45-day annual refund as `train-subscription-02`, and `eval-standard-shipping` asks what `train-shipping-01` teaches. An adapter can pass those by memory. The 40 stress questions are written in customer language and must not share an 8-word run or a near-duplicate wording with any training example; one draft question failed that check and was rephrased.
*Not picked:* LLM-generated questions (they echo the documents' wording).

### 6. Staleness via a counterfactual copy of the policies
`data/evaluation/counterfactual_kb/` changes 12 values (refund window 30 → 45 days, standard shipping 3–5 → 2–4 days, and so on). Nine of the old values are taught by the training data; three are not and act as a control. If the adapter repeats a taught value while the evidence says otherwise, that is the maintenance cost the brief asks about, measured instead of argued.
*Not picked:* editing the real policies (it would break the given set).

### 7. Forgetting check: everyday instructions plus a public benchmark sample
The lecture rule: a fine-tune is better only if nothing you need got worse. 20 rule-checked everyday instructions catch support-style leaking into general answers (a citation after "12"); 100 ARC-Easy questions (seed 2026, 4 choices each) are a shared exam before and after the adapter.
*Not picked:* a full benchmark harness (slow on a laptop, and it compares models rather than testing this job).

### 8. Decision rule written before any model ran
`docs/decision-rule.md` fixes the four conditions and thresholds, and the M5 report applies it in code. Freezing the rule and the sets (`eval.lock`, a hook, a CI test) removes the temptation to move the goalposts after seeing results.

### 9. One paragraph per chunk, title prepended
The policies are 2–3 short paragraphs each; a paragraph holds one condition with its consequence. 15 chunks, so exact search in Qdrant takes under a millisecond and recall@3 is 1.0 everywhere. Chunking experiments would have nothing to fix here (the owner's RAG project tested them on a similar corpus: no gain).
*Not picked:* fixed word windows, overlap, hybrid BM25 search.

### 10. Threshold from calibration only, kept even though it is strict
The widest-margin rule on 8 calibration cases picks 0.47. On the stress set that refuses 6 answerable questions before the model sees them. Changing the rule after seeing stress scores would be tuning on the test set, so 0.47 stays for the verdict and a what-if at 0.30 is reported next to it.
*Not picked:* hand-picking a lower threshold now.

### 11. Loss on answer tokens only, same prompt for training and inference
`prompts.py` renders training rows and inference questions through one function and the tokenizer's chat template. The prompt part of each training example is masked (-100), so the adapter learns the reply, not the evidence. Over-long examples fail loudly instead of being truncated.
*Not picked:* training on the full text (it would also learn to reproduce the policies).

### 12. One base model in memory, adapters switched by name
The generator loads SmolLM2 once and attaches all five adapters; S1/S2 run with the adapter disabled. So "the only difference is the adapter" holds in code, not just on paper.
*Not picked:* separate model objects per arm (more memory, and a chance of loading a different revision).

### 13. The pre-registered model switch did not trigger
The rule said: move every arm to the 360M model only if all arms score below 0.20 on the stress set at M3. S2 (0.25) and S3 (0.275) did not, so the weaker 135M model stays even though its answers are often wrong. Following the rule matters more than a nicer-looking benchmark.

### 14. One run file per (set, system, seed, threshold), committed
`reports/runs/*.json` hold every answer with its evidence, status and scores, plus the model revision, prompt hash and git commit. Reports and README numbers are rebuilt from them (`hybrid report`), never typed. About 1 MB in git; worth it, because a reviewer can check any number without a GPU.
*Not picked:* MLflow (no server needed for 60 runs), keeping runs out of git.

### 15. ARC-Easy scored by option likelihood, not a letter
Following the lm-eval harness: each option's text is scored by mean token log-probability after "Question: ... Answer:". A 135M model asked for a letter answers near chance, which would make the forgetting check blind.
*Not picked:* letter scoring (tried first: 0.20, below chance), generation plus parsing.

### 16. The labeler does not see which system wrote an answer
Seeing "LoRA" next to an answer invites bias either way. The 40 items are shuffled and blind; the system is stored in `data/labels/answers_to_label.json` for the analysis.

### 17. Judge: gpt-oss-120b on Groq, cached, one check against the owner
A different model family from SmolLM2, on the free tier the owner already uses. Every reply is cached in `reports/judge/cache.jsonl`, so re-runs cost nothing and anyone can audit it without a key. The prompt was written from the labeling rubric before the labels were read and was not changed after (no tuning half, by the owner's scope decision).
*Not picked:* a judge from the same family as the generator, tuning the judge prompt on the 20 labels.

### 18. Bootstrap over cases and seeds, McNemar as a second view
The C1 interval resamples both the 40 cases and the 5 adapter seeds, so it carries training noise as well as case noise. McNemar on the per-case majority vote is reported too; with few discordant cases it is the weaker test and is not used for the verdict.
*Not picked:* a t-test on five seed scores (ignores case noise), resampling cases only (ignores seed noise).

### 19. Frame the project as a deliberate small-model experiment; no further models or runs

*Chosen (owner, 2026-12-17):* present the 135M model as the point of the experiment (how far does a laptop-sized model get with RAG and fine-tuning?) and stop here: no SmolLM2-360M run, no cloud-model baseline, no further benchmark runs. Only the outstanding judge calls are finished.
*Why:* the question is about the low end, and the verdict was fixed by a pre-registered rule; more models would add a different study, not a better answer to this one. The model was originally the course's default, kept by the pre-registered rule; from now on the owner picks every model explicitly.
*Not picked:* a 360M comparison (would test model size, not fine-tuning), a Groq 70B "ceiling" line (cannot carry the adapter, so it answers a different question).
