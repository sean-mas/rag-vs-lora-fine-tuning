"""Real local LoRA training with PEFT: one adapter per seed, saved apart from the base model.

Loss is computed on the answer tokens only (the prompt is masked with -100), so the
adapter learns to write the reply, not to repeat the evidence. Over-long examples fail
loudly instead of being truncated.
"""

import hashlib
import json
import time
from dataclasses import asdict, dataclass

from .config import REPORTS, ROOT, TRAIN_FILE, Settings
from .datasets import load_training
from .modeling import device_name, load_base_model, load_tokenizer, parameter_counts, set_seed
from .prompts import messages, render, training_messages

SEEDS = [42, 7, 13, 21, 99]
LORA = {"r": 8, "lora_alpha": 16, "lora_dropout": 0.05, "target_modules": ["q_proj", "v_proj"]}
OPTIMIZER = {"name": "AdamW", "batch_size": 1, "betas": [0.9, 0.999], "weight_decay": 0.01}


@dataclass
class TrainingSummary:
    seed: int
    base_model: str
    base_model_revision: str
    adapter_path: str
    device: str
    lora: dict
    optimizer: dict
    epochs: int
    learning_rate: float
    max_sequence_length: int
    prompt_format: str
    training_data_sha256: str
    examples: int
    trainable_parameters: int
    total_parameters: int
    trainable_share: float
    loss_per_epoch: list[float]
    seconds: float
    adapter_sha256: str
    adapter_bytes: int


def encode(tokenizer, example: dict, max_len: int):
    """Token IDs and labels for one example; labels are -100 on every prompt token."""
    import torch

    prompt = render(tokenizer, messages(example["question"], example["context"]), add_generation_prompt=True)
    full = render(tokenizer, training_messages(example), add_generation_prompt=False)
    if not full.startswith(prompt):
        raise ValueError(f"{example['id']}: chat template does not extend the prompt; cannot mask it")
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    if len(ids) > max_len:
        raise ValueError(f"{example['id']}: {len(ids)} tokens > max_sequence_length {max_len}")
    labels = [-100] * len(p_ids) + ids[len(p_ids) :]
    if all(x == -100 for x in labels):
        raise ValueError(f"{example['id']}: no answer tokens to learn")
    return torch.tensor([ids]), torch.tensor([labels])


def adapter_dir(settings: Settings, seed: int):
    return ROOT / settings.adapter_dir / f"seed-{seed}"


def _sha_dir(path) -> str:
    h = hashlib.sha256()
    for f in sorted(p for p in path.rglob("*") if p.is_file() and p.name != "training_summary.json"):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def train(settings: Settings, seed: int, epochs: int | None = None, log=print) -> TrainingSummary:
    import torch
    from peft import LoraConfig, get_peft_model

    set_seed(seed)
    device = device_name()
    tok = load_tokenizer(settings)
    model = get_peft_model(load_base_model(settings, device), LoraConfig(task_type="CAUSAL_LM", **LORA))
    trainable, total = parameter_counts(model)
    rows = load_training()
    data = [encode(tok, r, settings.max_sequence_length) for r in rows]
    opt = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=settings.learning_rate,
        betas=tuple(OPTIMIZER["betas"]),
        weight_decay=OPTIMIZER["weight_decay"],
    )
    n_epochs = epochs or settings.train_epochs
    gen = torch.Generator().manual_seed(seed)
    losses, start = [], time.perf_counter()
    model.train()
    for epoch in range(n_epochs):
        order = torch.randperm(len(data), generator=gen).tolist()
        total_loss = 0.0
        for i in order:
            ids, labels = data[i]
            out = model(input_ids=ids.to(device), labels=labels.to(device))
            out.loss.backward()
            opt.step()
            opt.zero_grad()
            total_loss += out.loss.item()
        losses.append(round(total_loss / len(data), 4))
        log(f"seed {seed} epoch {epoch + 1}/{n_epochs} loss {losses[-1]:.4f}")
    out_dir = adapter_dir(settings, seed)
    model.save_pretrained(out_dir)
    seconds = round(time.perf_counter() - start, 1)
    summary = TrainingSummary(
        seed=seed,
        base_model=settings.base_model,
        base_model_revision=settings.base_model_revision,
        adapter_path=out_dir.relative_to(ROOT).as_posix(),
        device=device,
        lora=LORA,
        optimizer=OPTIMIZER,
        epochs=n_epochs,
        learning_rate=settings.learning_rate,
        max_sequence_length=settings.max_sequence_length,
        prompt_format="tokenizer chat template: system + user('Evidence: ... Question: ...') + assistant answer; "
        "loss on answer tokens only",
        training_data_sha256=hashlib.sha256(TRAIN_FILE.read_bytes()).hexdigest(),
        examples=len(rows),
        trainable_parameters=trainable,
        total_parameters=total,
        trainable_share=round(trainable / total, 5),
        loss_per_epoch=losses,
        seconds=seconds,
        adapter_sha256=_sha_dir(out_dir),
        adapter_bytes=(out_dir / "adapter_model.safetensors").stat().st_size,
    )
    text = json.dumps(asdict(summary), indent=2) + "\n"
    (out_dir / "training_summary.json").write_text(text)
    # A committed copy: the adapter weights stay out of git, the record of how they were made does not.
    (REPORTS / "training").mkdir(parents=True, exist_ok=True)
    (REPORTS / "training" / f"seed-{seed}.json").write_text(text)
    return summary
