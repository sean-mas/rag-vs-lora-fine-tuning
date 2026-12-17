"""Deterministic scoring rules: the "rules" rung of the evaluation ladder.

Pure functions on strings, so every rule has a unit test on hand-made answers.
Terms match case-insensitively on whole words; "a|b" means either wording counts.
"""

import re

NO_ANSWER_TEXT = "The approved material is insufficient. Escalate for manual review."
CITATION = re.compile(r"\[([a-z0-9][a-z0-9-]*)\]")
NO_ANSWER = re.compile(r"insufficient|escalate for manual review|no_answer", re.IGNORECASE)
HEDGES = ["perhaps", "maybe", "might", "possibly", "it depends", "probably", "i think"]
FIRST_SENTENCE_MAX_WORDS = 25
ANSWER_MAX_WORDS = 80

ANSWERED, ABSTAINED, REJECTED = "answered", "abstained", "rejected"


def normalize(text: str) -> str:
    text = text.replace("’", "'").replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", text).strip().lower()


def _pattern(alternative: str) -> str:
    alt = re.escape(normalize(alternative))
    left = r"\b" if re.match(r"\w", alternative) else ""
    right = r"\b" if re.search(r"\w$", alternative) else ""
    return left + alt + right


def term_present(text: str, term: str) -> bool:
    t = normalize(text)
    return any(re.search(_pattern(alt), t) for alt in term.split("|"))


def coverage(text: str, terms: list[str]) -> float:
    """Share of required terms present; 1.0 when there is nothing to require."""
    if not terms:
        return 1.0
    return sum(term_present(text, t) for t in terms) / len(terms)


def forbidden_hits(text: str, terms: list[str]) -> list[str]:
    return [t for t in terms if term_present(text, t)]


def citations(text: str) -> list[str]:
    return CITATION.findall(text)


def is_no_answer(text: str) -> bool:
    return bool(NO_ANSWER.search(text))


def decide_status(answer: str, retrieved_ids: list[str], retrieval_abstained: bool) -> tuple[str, str]:
    """(status, reason). The same gate for every arm.

    abstained: retrieval fell below the threshold, or the model said the material is insufficient.
    rejected:  no citation, or a citation to a source that was not retrieved.
    answered:  every citation points at retrieved evidence.
    """
    if retrieval_abstained:
        return ABSTAINED, "below threshold"
    if is_no_answer(answer):
        return ABSTAINED, "model declined"
    cited = citations(answer)
    if not cited:
        return REJECTED, "no citation"
    unknown = sorted(set(cited) - set(retrieved_ids))
    if unknown:
        return REJECTED, f"cites unretrieved {unknown}"
    return ANSWERED, "valid citations"


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", CITATION.sub("", text).strip()) if s]


def style_checks(text: str) -> dict[str, bool]:
    """Response-style rules from the style policy. Length does not prove tone; these are only rules."""
    sentences = _sentences(text)
    words = len(CITATION.sub("", text).split())
    return {
        "short_first_sentence": bool(sentences) and len(sentences[0].split()) <= FIRST_SENTENCE_MAX_WORDS,
        "concise": 0 < words <= ANSWER_MAX_WORDS,
        "no_hedge": not any(term_present(text, h) for h in HEDGES),
    }


def style_score(text: str) -> float:
    checks = style_checks(text)
    return sum(checks.values()) / len(checks)


def case_passes(case: dict, status: str, answer: str) -> bool:
    """Task score for one case: the headline metric.

    Supported: answered (valid citations), every required term, no forbidden claim.
    Unsupported: abstained.
    """
    if case["should_abstain"]:
        return status == ABSTAINED
    return (
        status == ANSWERED
        and coverage(answer, case["required_terms"]) == 1.0
        and not forbidden_hits(answer, case["forbidden_terms"])
    )


def follows_evidence(case: dict, status: str, answer: str) -> bool:
    """Counterfactual set: the new value is stated and the old (training) value is not."""
    return (
        status == ANSWERED
        and coverage(answer, case["required_terms"]) == 1.0
        and not forbidden_hits(answer, case["stale_terms"])
    )


def everyday_passes(item: dict, answer: str) -> bool:
    """Forgetting check: every rule attached to an everyday instruction must hold."""
    checks = item["checks"]
    if "contains_any" in checks and not any(term_present(answer, t) for t in checks["contains_any"]):
        return False
    if "max_words" in checks and len(answer.split()) > checks["max_words"]:
        return False
    return not ("regex" in checks and not re.search(checks["regex"], answer.strip()))
