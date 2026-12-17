"""What a policy change does to each half of the hybrid.

Retrieval reads the policy files on every run, so it is current the moment a file changes.
The adapter learned from training examples that quote policy text; when that text changes,
those examples are stale and the adapter should be retrained and re-benchmarked.
This check lists them by comparing every quoted sentence with the current policies.
"""

import re
from pathlib import Path

from .config import KB_DIR
from .datasets import content_words, jaccard, load_kb, load_training

LINE = re.compile(r"^\[([a-z0-9-]+)\]\s*(.+)$")
NUMBER = re.compile(
    r"\b\d+(?:[.,]\d+)?\b|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|twice|once)\b", re.IGNORECASE
)
MIN_MATCH = 0.35  # content-word Jaccard to the closest policy sentence


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def _numbers(text: str) -> set[str]:
    return {n.lower() for n in NUMBER.findall(text)}


def check_sentence(sentence: str, policy_sentences: list[str]) -> str | None:
    """None if the policy still says this; otherwise why not.

    Training contexts paraphrase the policies, so exact matching fails. The closest policy
    sentence (by content words) must carry the same numbers: a value change
    (30 -> 45 days) is exactly the change that makes an adapter stale.
    """
    words = content_words(sentence)
    best = max(policy_sentences, key=lambda p: jaccard(words, content_words(p)), default="")
    if jaccard(words, content_words(best)) < MIN_MATCH:
        return None  # a paraphrase or a style hint, not a quoted rule: nothing to compare
    missing = _numbers(sentence) - _numbers(best)
    return (
        f"value changed: {sorted(missing)} -> {sorted(_numbers(best) - _numbers(sentence))}"
        if missing
        else None
    )


def stale_training_rows(kb_dir: Path = KB_DIR) -> list[dict]:
    """Training rows quoting a policy sentence the current policies no longer support."""
    kb = {doc: _sentences(" ".join(text.split())) for doc, text in load_kb(kb_dir).items()}
    stale = []
    for row in load_training():
        for line in row["context"].splitlines():
            m = LINE.match(line.strip())
            if not m:
                continue
            doc, quoted = m.groups()
            for sentence in _sentences(quoted):
                why = "policy file removed" if doc not in kb else check_sentence(sentence, kb[doc])
                if why:
                    stale.append({"id": row["id"], "source": doc, "sentence": sentence, "why": why})
    return stale
