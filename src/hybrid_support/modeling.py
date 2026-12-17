"""Load the base model and tokenizer, pick a device, attach adapters."""

import os
import random

import numpy as np

from .config import Settings


def device_name() -> str:
    import torch

    forced = os.getenv("HYBRID_DEVICE", "").strip()
    if forced:
        return forced
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_tokenizer(settings: Settings):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(settings.base_model, revision=settings.base_model_revision or None)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_base_model(settings: Settings, device: str | None = None):
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        settings.base_model, revision=settings.base_model_revision or None, dtype=torch.float32
    )
    return model.to(device or device_name())


def parameter_counts(model) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
