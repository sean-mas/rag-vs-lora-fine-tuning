"""Command line: `uv run hybrid --help`.

Commands are added milestone by milestone; CLAUDE.md must name every one
(tests/test_claude_md.py checks this).
"""

import json

import click

from .config import load_settings


@click.group()
def main() -> None:
    """Hybrid RAG + LoRA support assistant and its benchmark."""


@main.command()
def config() -> None:
    """Show the resolved settings (defaults, .env overrides, pinned revisions)."""
    click.echo(json.dumps(load_settings().as_dict(), indent=2))
