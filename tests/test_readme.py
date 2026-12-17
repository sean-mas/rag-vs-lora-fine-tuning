"""The README's results block matches the saved results (no hand-typed numbers)."""

import pytest

from hybrid_support.config import REPORTS
from hybrid_support.evaluation_report import README, START, readme_results


@pytest.mark.skipif(not (REPORTS / "verdict.json").exists(), reason="no verdict yet")
def test_readme_results_block_is_current():
    text = README.read_text()
    assert START in text, "README has no results block"
    assert readme_results() in text, "README results drifted: run `uv run hybrid write-report`"
