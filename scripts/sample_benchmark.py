"""One-off: draw the fixed 100-question ARC-Easy sample used by the forgetting check.

Source: allenai/ai2_arc (ARC-Easy, test split), CC BY-SA 4.0, via the Hugging Face
dataset viewer API. Run once at M1; the output is committed and frozen in eval.lock.

    uv run python scripts/sample_benchmark.py
"""

import json
import random
import urllib.request
from pathlib import Path

API = "https://datasets-server.huggingface.co/rows?dataset=allenai/ai2_arc&config=ARC-Easy&split=test"
OUT = Path(__file__).resolve().parents[1] / "data" / "evaluation" / "benchmark_arc_easy.json"
SEED, N = 2026, 100


def fetch_all() -> list[dict]:
    rows, offset = [], 0
    while True:
        with urllib.request.urlopen(f"{API}&offset={offset}&length=100", timeout=60) as r:
            page = json.load(r)
        rows += [x["row"] for x in page["rows"]]
        offset += 100
        if offset >= page["num_rows_total"]:
            return rows


def main() -> None:
    rows = [r for r in fetch_all() if len(r["choices"]["label"]) == 4]  # same chance level for every item
    sample = sorted(random.Random(SEED).sample(rows, N), key=lambda r: r["id"])
    items = [
        {
            "id": r["id"],
            "question": r["question"],
            "choices": dict(zip(r["choices"]["label"], r["choices"]["text"], strict=True)),
            "answer": r["answerKey"],
        }
        for r in sample
    ]
    meta = {
        "source": "allenai/ai2_arc ARC-Easy test",
        "license": "CC BY-SA 4.0",
        "seed": SEED,
        "n": N,
        "filter": "4 answer choices",
    }
    OUT.write_text(json.dumps({"meta": meta, "items": items}, indent=2, ensure_ascii=False) + "\n")
    print(f"{len(rows)} eligible rows, wrote {len(items)} to {OUT.name}")


if __name__ == "__main__":
    main()
