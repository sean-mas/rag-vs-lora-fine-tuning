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


@main.command()
def validate() -> None:
    """Check data contracts, eval/training separation and the eval.lock freeze."""
    from .datasets import validate as run_validation

    rep = run_validation()
    click.echo("Records: " + ", ".join(f"{k} {v}" for k, v in rep.counts.items()))
    for w in rep.warnings:
        click.echo(f"warning  {w}")
    for e in rep.errors:
        click.echo(f"ERROR    {e}")
    click.echo("OK" if rep.ok else f"{len(rep.errors)} error(s)")
    raise SystemExit(0 if rep.ok else 1)


@main.command()
@click.option("--yes", is_flag=True, help="Confirm the owner approved the eval sets.")
def freeze(yes: bool) -> None:
    """Write data/evaluation/eval.lock (SHA-256 per file). Only after the owner's M1 approval."""
    from .datasets import write_lock

    if not yes:
        raise click.UsageError("Freezing needs the owner's approval: rerun with --yes.")
    hashes = write_lock()
    click.echo(f"Froze {len(hashes)} files in data/evaluation/eval.lock")
