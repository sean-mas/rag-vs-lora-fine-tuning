# Intent

Status: **draft**. The owner approves it at the M1 gate; after that, changes need a new dated section, never an edit.

## Goal

Find out, with held-out evidence, whether a locally trained LoRA adapter is worth adding to a working RAG support assistant for Northstar.

Two questions decide it:

1. Does the adapter beat a **cheap prompt fix** (a few-shot example in the prompt) on the same retriever, the same evidence and the same cases?
2. When a policy changes, does the adapter **follow the new evidence**, or repeat the value it memorized in training?

A third guards the answer: did the adapter make the model **worse at anything else** (forgetting)?

## Who it is for

- **Northstar support agents:** short, cited, action-first replies; a refusal when the policy doesn't cover the question.
- **The course teacher:** every item of the brief's acceptance checklist, explainable out loud.
- **Portfolio readers:** a clear result line, honest about what was not proven.

## Success

The verdict (keep, revise or reject the hybrid) is printed by code from the frozen decision rule in [`../decision-rule.md`](../decision-rule.md), written before any model runs. The project succeeds when that verdict is backed by the benchmark, whichever way it goes. A "reject" with clean evidence is a success.

## Non-goals

- Making the adapter win. Tuning toward the test sets is not allowed.
- A served API or UI. The deliverable is the benchmark, the report and a released adapter.
- Paid APIs. Local models; the optional judge uses the Groq free tier only.

## Constraints

- Training, policy and evaluation data stay separate; eval sets are frozen at M1 (hash-checked in CI).
- Same retriever, same prompt skeleton and same threshold for every compared system.
- Runs on a MacBook (MPS) for the full benchmark and on CPU in CI for the smoke test.
