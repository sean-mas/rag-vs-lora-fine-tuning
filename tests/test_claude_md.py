"""CLAUDE.md stays true: it must name every CLI command and every workflow file."""

from hybrid_support.cli import main
from hybrid_support.config import ROOT

CLAUDE_MD = (ROOT / "CLAUDE.md").read_text()


def test_every_cli_command_is_documented():
    missing = [name for name in main.commands if f"hybrid {name}" not in CLAUDE_MD]
    assert not missing, f"Add these commands to CLAUDE.md: {missing}"


def test_every_workflow_is_documented():
    workflows = [p.name for p in (ROOT / ".github" / "workflows").glob("*.yml")]
    assert workflows
    missing = [w for w in workflows if w not in CLAUDE_MD]
    assert not missing, f"Add these workflows to CLAUDE.md: {missing}"
