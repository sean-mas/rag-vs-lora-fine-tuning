"""Paths and settings shared by every command.

Defaults match `.env.example`. A `.env` file overrides them; nothing else does.
Model revisions are pinned so a rerun downloads the same weights.
"""

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
KB_DIR = DATA / "knowledge_base"
TRAIN_FILE = DATA / "training" / "instruction_examples.jsonl"
EVAL_DIR = DATA / "evaluation"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
RUNS = REPORTS / "runs"

load_dotenv(ROOT / ".env")

# Pinned revisions (Hugging Face commit hashes), used when the .env leaves them empty.
PINNED_REVISIONS = {
    "HuggingFaceTB/SmolLM2-135M-Instruct": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
    "sentence-transformers/all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
}


def calibrated_threshold(default: float = 0.30) -> float:
    """The evidence threshold chosen on calibration.json (`hybrid calibrate`), else the default."""
    path = REPORTS / "threshold.json"
    return json.loads(path.read_text())["threshold"] if path.exists() else default


def _env(name: str, default: str) -> str:
    value = os.getenv(name, "").strip()
    return value or default


@dataclass(frozen=True)
class Settings:
    base_model: str = "HuggingFaceTB/SmolLM2-135M-Instruct"
    base_model_revision: str = ""
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_revision: str = ""
    adapter_dir: str = "artifacts/adapters"
    top_k: int = 3
    min_score: float = 0.30
    max_sequence_length: int = 256  # training: prompt + answer
    max_prompt_tokens: int = 512  # inference: S2 carries one worked example, so prompts run longer
    max_new_tokens: int = 80
    train_epochs: int = 8
    learning_rate: float = 2e-4
    random_seed: int = 42

    def resolved(self) -> "Settings":
        """Fill empty revisions with the pinned defaults."""
        return Settings(
            **{
                **asdict(self),
                "base_model_revision": self.base_model_revision or PINNED_REVISIONS.get(self.base_model, ""),
                "embedding_revision": self.embedding_revision
                or PINNED_REVISIONS.get(self.embedding_model, ""),
            }
        )

    def as_dict(self) -> dict:
        return asdict(self)


def load_settings() -> Settings:
    """Settings from the environment (`.env`), with pinned revisions filled in."""
    d = Settings()
    return Settings(
        base_model=_env("BASE_MODEL", d.base_model),
        base_model_revision=_env("BASE_MODEL_REVISION", ""),
        embedding_model=_env("EMBEDDING_MODEL", d.embedding_model),
        embedding_revision=_env("EMBEDDING_REVISION", ""),
        adapter_dir=_env("ADAPTER_DIR", d.adapter_dir),
        top_k=int(_env("TOP_K", str(d.top_k))),
        min_score=float(_env("MIN_SCORE", str(calibrated_threshold(d.min_score)))),
        max_sequence_length=int(_env("MAX_SEQUENCE_LENGTH", str(d.max_sequence_length))),
        max_prompt_tokens=int(_env("MAX_PROMPT_TOKENS", str(d.max_prompt_tokens))),
        max_new_tokens=int(_env("MAX_NEW_TOKENS", str(d.max_new_tokens))),
        train_epochs=int(_env("TRAIN_EPOCHS", str(d.train_epochs))),
        learning_rate=float(_env("LEARNING_RATE", str(d.learning_rate))),
        random_seed=int(_env("RANDOM_SEED", str(d.random_seed))),
    ).resolved()
