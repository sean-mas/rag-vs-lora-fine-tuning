"""Settings resolve to pinned model revisions, so reruns download the same weights."""

from click.testing import CliRunner

from hybrid_support.cli import main
from hybrid_support.config import KB_DIR, TRAIN_FILE, Settings, load_settings


def test_default_models_get_pinned_revisions():
    s = Settings().resolved()
    assert len(s.base_model_revision) == 40
    assert len(s.embedding_revision) == 40


def test_explicit_revision_wins_over_the_pin():
    s = Settings(base_model_revision="abc").resolved()
    assert s.base_model_revision == "abc"


def test_env_override(monkeypatch):
    monkeypatch.setenv("TOP_K", "5")
    assert load_settings().top_k == 5


def test_data_paths_exist():
    assert KB_DIR.is_dir()
    assert TRAIN_FILE.is_file()


def test_config_command_prints_settings():
    result = CliRunner().invoke(main, ["config"])
    assert result.exit_code == 0
    assert '"top_k"' in result.output
