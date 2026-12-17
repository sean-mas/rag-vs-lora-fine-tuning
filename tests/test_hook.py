"""The frozen-data hook blocks edits to eval and training files once eval.lock exists."""

import json
import subprocess
import sys

from hybrid_support.config import ROOT

HOOK = ROOT / "scripts" / "hooks" / "protect_frozen.py"
LOCK = ROOT / "data" / "evaluation" / "eval.lock"


def run_hook(path: str) -> int:
    event = json.dumps({"tool_name": "Edit", "tool_input": {"file_path": str(ROOT / path)}})
    return subprocess.run(
        [sys.executable, str(HOOK)], check=False, input=event, text=True, capture_output=True
    ).returncode


def test_hook_blocks_frozen_files_only_after_freeze():
    expected = 2 if LOCK.exists() else 0
    assert run_hook("data/evaluation/stress.json") == expected
    assert run_hook("data/training/instruction_examples.jsonl") == expected
    assert run_hook("src/hybrid_support/metrics.py") == 0
    assert run_hook("data/knowledge_base/refunds.md") == 0
