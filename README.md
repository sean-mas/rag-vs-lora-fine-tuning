# RAG vs LoRA Fine-Tuning

[![CI](https://github.com/sean-mas/rag-vs-lora-fine-tuning/actions/workflows/ci.yml/badge.svg)](https://github.com/sean-mas/rag-vs-lora-fine-tuning/actions/workflows/ci.yml)

A support assistant that answers from approved policy documents with citations, built twice: once as plain retrieval-augmented generation (RAG), once with a small locally trained LoRA adapter on top. The benchmark asks whether the adapter beats a cheap prompt fix on the same retriever, and whether it goes stale when a policy changes.

**Status:** work in progress (M0 of 7). The result line arrives with the benchmark.

## Context

- **What it is:** the fine-tuning + RAG project in the Machine Learning Engineering course by Spiced Academy (neuefische), December 2026.
- **The brief:** build baseline RAG and hybrid RAG + LoRA for "Northstar", a fictional subscription and workshop platform, over 6 support policies; train a real adapter locally; compare both on the same held-out cases; recommend keeping, revising or rejecting the hybrid.
- **What I add:** a few-shot prompt control, a stress set, a "policy changed" set for staleness, a forgetting check, 5 training seeds with confidence intervals, and a decision rule written before any model ran.
- **How it is built:** with [Claude Code](https://claude.com/claude-code), following an agent development lifecycle: [intent](docs/adlc/intent.md), [spec](docs/adlc/spec.md), [plan](docs/adlc/plan.md), [log](docs/adlc/log.md). Every choice and its alternative is in [docs/decisions.md](docs/decisions.md).

## Quick start

```bash
uv sync
uv run pytest
uv run hybrid config
```

Requires [uv](https://docs.astral.sh/uv/) 0.13.5+ and Python 3.13. No API keys; models download from the Hugging Face Hub on first use.
