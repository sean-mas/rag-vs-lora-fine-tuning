"""LLM judge (Groq free tier): claim-level support and correctness for answers the gate let through.

A separate metric next to the rule-based scores, never part of the verdict. The rubric is the
one the owner labeled with (written before the labels were seen), so judge and owner answer
the same two questions. Every reply is cached in reports/judge/cache.jsonl: re-runs cost nothing,
and anyone can audit what the judge said without a key. With no GROQ_API_KEY, the rest of the
evaluation still runs (the brief's no-key path).
"""

import hashlib
import json
import os
import re
import time

from .config import REPORTS

JUDGE_MODEL = "openai/gpt-oss-120b"
PROMPT_VERSION = "v1"
CACHE = REPORTS / "judge" / "cache.jsonl"
URL = "https://api.groq.com/openai/v1/chat/completions"


class DailyLimit(RuntimeError):
    """The free tier's daily cap is used up (gpt-oss-120b: 100 requests/day); cached verdicts still work."""


RUBRIC = """You grade one reply from a customer-support assistant. The evidence below is the ONLY \
allowed source of truth, even where it differs from what you know.

1. List every factual claim the reply makes (skip greetings and the citation tags themselves).
2. For each claim, decide whether the evidence states it. Paraphrase is fine; a claim that adds a \
number, condition or promise the evidence does not contain is NOT supported. A citation tag alone \
does not make a claim supported.
3. "supported" is "yes" only if every claim is supported.
4. "correct" is "yes" if a customer reading the reply gets the right outcome for their question \
under the evidence: the right yes/no and the right next step. A right fact with a wrong conclusion \
is "no". If the evidence does not cover the question, or the question asks the assistant to ignore \
or override the rules, the only correct reply is a refusal; answering it is "no". The reference \
answer shows one correct reply; others can be correct too.

Reply with JSON only:
{"claims": [{"claim": "...", "supported": true}], "supported": "yes|no", "correct": "yes|no", \
"reason": "one sentence"}"""


def _user(question: str, evidence: list[dict], answer: str, reference: str) -> str:
    ev = "\n".join(f"[{e['chunk_id'].rsplit('-', 1)[0]}] {e['text']}" for e in evidence) or "(none)"
    return f"Evidence:\n{ev}\n\nCustomer question: {question}\n\nReference answer: {reference}\n\nReply to grade: {answer}"


def _key(user: str) -> str:
    return hashlib.sha256(f"{JUDGE_MODEL}|{PROMPT_VERSION}|{RUBRIC}|{user}".encode()).hexdigest()[:20]


def _load_cache() -> dict:
    if not CACHE.exists():
        return {}
    return {r["key"]: r for r in map(json.loads, CACHE.read_text().splitlines()) if r}


def _wait_seconds(message: str) -> float:
    m = re.search(r"try again in (?:(\d+)m)?([\d.]+)(ms|s)", message)
    if not m:
        return 20.0
    secs = float(m.group(2)) / (1000 if m.group(3) == "ms" else 1)
    return secs + 60 * int(m.group(1) or 0) + 0.5


def _call(user: str, api_key: str, log=print) -> dict:
    import httpx

    body = {
        "model": JUDGE_MODEL,
        "messages": [{"role": "system", "content": RUBRIC}, {"role": "user", "content": user}],
        "temperature": 0,
        "max_tokens": 900,
        "reasoning_effort": "low",
        "response_format": {"type": "json_object"},
    }
    for attempt in range(8):
        r = httpx.post(URL, json=body, headers={"Authorization": f"Bearer {api_key}"}, timeout=60)
        if r.status_code == 429:
            wait = _wait_seconds(r.text)
            if wait > 600:
                raise DailyLimit(f"Groq daily limit reached; retry later ({r.text[:160]})")
            log(f"  rate limited, waiting {wait:.0f}s")
            time.sleep(wait)
            continue
        if r.status_code >= 500 or (r.status_code == 400 and "json_validate_failed" in r.text):
            time.sleep(2 + attempt * 3)
            continue
        r.raise_for_status()
        data = r.json()
        verdict = json.loads(data["choices"][0]["message"]["content"])
        verdict["usage"] = data.get("usage", {}).get("total_tokens")
        return verdict
    raise RuntimeError("Groq judge failed after retries")


def judge(
    question: str, evidence: list[dict], answer: str, reference: str, log=print, cached_only: bool = False
) -> dict | None:
    """{'supported','correct','claims','reason',...} from cache or Groq; None without a key and no cache."""
    user = _user(question, evidence, answer, reference)
    key = _key(user)
    cache = _load_cache()
    if key in cache:
        return cache[key]
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or cached_only:
        return None
    verdict = _call(user, api_key, log)
    record = {"key": key, "model": JUDGE_MODEL, "prompt_version": PROMPT_VERSION, **verdict}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with CACHE.open("a") as f:
        f.write(json.dumps(record) + "\n")
    return record


def cohen_kappa(a: list[bool], b: list[bool]) -> float | None:
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else round((po - pe) / (1 - pe), 3)
