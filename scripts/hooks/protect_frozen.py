"""Claude Code PreToolUse hook: refuse edits to frozen data.

Frozen once data/evaluation/eval.lock exists: everything in data/evaluation/ and
the training file. CI's eval.lock test is the backstop for any other route.
Exit code 2 blocks the tool call and shows the message to the agent.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FROZEN = [ROOT / "data" / "evaluation", ROOT / "data" / "training"]
LOCK = ROOT / "data" / "evaluation" / "eval.lock"


def main() -> int:
    event = json.load(sys.stdin)
    target = event.get("tool_input", {}).get("file_path") or event.get("tool_input", {}).get("notebook_path")
    if not target or not LOCK.exists():
        return 0
    path = Path(target).resolve()
    if any(path == f or f in path.parents for f in FROZEN):
        print(
            f"Blocked: {path.relative_to(ROOT)} is frozen (eval contract, M1). "
            "Changing it needs the owner's approval, a dated entry in docs/adlc/log.md, "
            "and a new eval.lock via `uv run hybrid freeze --yes`.",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
