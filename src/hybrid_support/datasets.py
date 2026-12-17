"""Load the three data layers and check their contracts.

Policies, training examples and eval sets stay separate. `validate()` returns
problems instead of raising, so the CLI can show all of them at once.
"""

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .config import EVAL_DIR, KB_DIR, TRAIN_FILE

LOCK_FILE = EVAL_DIR / "eval.lock"
CASE_SETS = ["cases", "calibration", "stress", "counterfactual"]  # "cases" is the course's given set
TRAIN_FIELDS = ["id", "context", "question", "answer", "reference_ids"]
CASE_FIELDS = ["id", "question", "expected_sources", "required_terms", "forbidden_terms", "should_abstain"]
SHINGLE = 8  # words; a shared run this long counts as contamination


def load_kb(directory: Path = KB_DIR) -> dict[str, str]:
    """Policy text by source ID (the file stem)."""
    return {p.stem: p.read_text() for p in sorted(directory.glob("*.md"))}


def load_training(path: Path = TRAIN_FILE) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_cases(name: str) -> list[dict]:
    return json.loads((EVAL_DIR / f"{name}.json").read_text())


def load_everyday() -> list[dict]:
    return load_cases("everyday")


def load_benchmark() -> list[dict]:
    return json.loads((EVAL_DIR / "benchmark_arc_easy.json").read_text())["items"]


def load_given_references() -> dict[str, str]:
    refs = json.loads((EVAL_DIR / "given_references.json").read_text())
    return {k: v for k, v in refs.items() if not k.startswith("_")}


STOPWORDS = {
    "a",
    "an",
    "the",
    "is",
    "are",
    "be",
    "can",
    "could",
    "does",
    "do",
    "did",
    "to",
    "of",
    "for",
    "in",
    "on",
    "at",
    "and",
    "or",
    "what",
    "how",
    "my",
    "i",
    "you",
    "it",
    "its",
    "this",
    "that",
    "with",
    "after",
    "before",
    "still",
    "their",
    "they",
    "customer",
    "customers",
    "should",
    "support",
}
NEAR_DUPLICATE = 0.5  # content-word Jaccard between an eval question and a training question


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def shingles(text: str, n: int = SHINGLE) -> set[tuple[str, ...]]:
    w = _words(text)
    return {tuple(w[i : i + n]) for i in range(len(w) - n + 1)}


def content_words(text: str) -> set[str]:
    return {w for w in _words(text) if w not in STOPWORDS}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors


def _check_training(rows: list[dict], kb: dict[str, str], rep: Report) -> None:
    ids = [r.get("id") for r in rows]
    if len(ids) != len(set(ids)):
        rep.errors.append("training: duplicate IDs")
    for r in rows:
        missing = [f for f in TRAIN_FIELDS if not r.get(f)]
        if missing:
            rep.errors.append(f"training {r.get('id')}: missing {missing}")
            continue
        for ref in r["reference_ids"]:
            if ref not in kb:
                rep.errors.append(f"training {r['id']}: unknown source {ref!r}")
            elif f"[{ref}]" not in r["context"]:
                rep.warnings.append(f"training {r['id']}: source {ref!r} listed but not in context")


def _check_cases(sets: dict[str, list[dict]], kb: dict[str, str], train_ids: set[str], rep: Report) -> None:
    seen: set[str] = set()
    for name, rows in sets.items():
        for c in rows:
            cid = c.get("id")
            missing = [f for f in CASE_FIELDS if f not in c]
            if missing:
                rep.errors.append(f"{name} {cid}: missing {missing}")
                continue
            if cid in seen:
                rep.errors.append(f"{name} {cid}: ID used twice across eval sets")
            seen.add(cid)
            if cid in train_ids:
                rep.errors.append(f"{name} {cid}: ID also in training data")
            for s in c["expected_sources"]:
                if s not in kb:
                    rep.errors.append(f"{name} {cid}: unknown source {s!r}")
            if c["should_abstain"] and (c["expected_sources"] or c["required_terms"]):
                rep.errors.append(f"{name} {cid}: abstain case must not expect sources or terms")
            if not c["should_abstain"] and not (c["expected_sources"] and c["required_terms"]):
                rep.errors.append(f"{name} {cid}: supported case needs sources and required terms")
            if name != "cases" and not c.get("reference_answer"):
                rep.errors.append(f"{name} {cid}: missing reference_answer")


def contamination(sets: dict[str, list[dict]], training: list[dict]) -> list[tuple[str, str, str, str]]:
    """(set, eval ID, training ID, why) for eval questions too close to a training example.

    Two tests on the question text: a shared 8-word run with the training question or answer,
    or a content-word Jaccard of 0.5 or more with the training question (a paraphrase).
    Reference answers are not compared: they quote the same policies the training answers quote.
    """
    hits = []
    for name, rows in sets.items():
        for c in rows:
            q_sh, q_cw = shingles(c["question"]), content_words(c["question"])
            for r in training:
                if q_sh & shingles(r["question"] + " " + r["answer"]):
                    hits.append((name, c["id"], r["id"], f"shares an {SHINGLE}-word run"))
                elif (j := jaccard(q_cw, content_words(r["question"]))) >= NEAR_DUPLICATE:
                    hits.append((name, c["id"], r["id"], f"near-duplicate question (Jaccard {j:.2f})"))
    return hits


def file_hashes() -> dict[str, str]:
    """SHA-256 of every frozen eval file, relative to data/evaluation."""
    files = sorted(p for p in EVAL_DIR.rglob("*") if p.is_file() and p != LOCK_FILE)
    return {p.relative_to(EVAL_DIR).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def write_lock() -> dict[str, str]:
    hashes = file_hashes()
    LOCK_FILE.write_text(json.dumps(hashes, indent=2) + "\n")
    return hashes


def lock_mismatches() -> list[str]:
    if not LOCK_FILE.exists():
        return ["eval.lock missing: run `uv run hybrid freeze` once the owner approves the sets"]
    locked = json.loads(LOCK_FILE.read_text())
    now = file_hashes()
    changed = [f for f in locked if now.get(f) != locked[f]]
    added = [f for f in now if f not in locked]
    return [f"changed after freeze: {f}" for f in changed] + [f"added after freeze: {f}" for f in added]


def validate() -> Report:
    rep = Report()
    kb = load_kb()
    cf_kb = load_kb(EVAL_DIR / "counterfactual_kb")
    training = load_training()
    sets = {name: load_cases(name) for name in CASE_SETS}
    rep.counts = {"policies": len(kb), "training": len(training)} | {k: len(v) for k, v in sets.items()}
    rep.counts |= {"everyday": len(load_everyday()), "benchmark": len(load_benchmark())}

    _check_training(training, kb, rep)
    _check_cases(sets, kb, {r["id"] for r in training}, rep)
    if set(cf_kb) != set(kb):
        rep.errors.append("counterfactual_kb must hold the same source IDs as the knowledge base")
    for c in sets["counterfactual"]:
        if not c.get("stale_terms"):
            rep.errors.append(f"counterfactual {c['id']}: missing stale_terms")
    refs = load_given_references()
    missing_refs = [c["id"] for c in sets["cases"] if c["id"] not in refs]
    if missing_refs:
        rep.errors.append(f"given_references.json lacks {missing_refs}")

    for name, cid, tid, why in contamination(sets, training):
        msg = f"{name} {cid}: {why} with training {tid}"
        # The given set is used as supplied, so overlap is reported. The counterfactual set asks
        # what training taught on purpose, with changed evidence, so overlap is its design.
        (rep.errors if name in ("calibration", "stress") else rep.warnings).append(msg)
    rep.errors += lock_mismatches()
    return rep
