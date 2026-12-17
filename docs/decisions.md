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
