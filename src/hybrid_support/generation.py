"""One generator for every arm: the base model, with or without a LoRA adapter.

The base weights load once; adapters load by name and are switched on or off, so the
only difference between S1/S2 and S3 is whether an adapter is active. Greedy decoding.
"""

import time
from contextlib import nullcontext

from .config import Settings
from .modeling import device_name, load_base_model, load_tokenizer
from .prompts import render


class Generator:
    def __init__(self, settings: Settings, adapters: dict[str, str] | None = None):
        """adapters: name -> folder, e.g. {"seed-42": "artifacts/adapters/seed-42"}."""
        self.settings = settings
        self.device = device_name()
        self.tokenizer = load_tokenizer(settings)
        model = load_base_model(settings, self.device)
        self.adapters = list(adapters or {})
        if adapters:
            from peft import PeftModel

            items = list(adapters.items())
            model = PeftModel.from_pretrained(model, items[0][1], adapter_name=items[0][0])
            for name, path in items[1:]:
                model.load_adapter(path, adapter_name=name)
        self.model = model.eval()

    def _context(self, adapter: str | None):
        if not self.adapters:
            if adapter:
                raise ValueError("no adapters loaded")
            return nullcontext()
        if adapter is None:
            return self.model.disable_adapter()
        self.model.set_adapter(adapter)
        return nullcontext()

    def prompt_ids(self, msgs: list[dict]):
        text = render(self.tokenizer, msgs, add_generation_prompt=True)
        ids = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
        if ids.shape[1] > self.settings.max_prompt_tokens:
            raise ValueError(f"prompt has {ids.shape[1]} tokens > {self.settings.max_prompt_tokens}")
        return ids.to(self.device)

    def generate(self, msgs: list[dict], adapter: str | None = None) -> tuple[str, float]:
        """(answer, seconds). Model loading is excluded from the time."""
        import torch

        ids = self.prompt_ids(msgs)
        start = time.perf_counter()
        with self._context(adapter), torch.no_grad():
            out = self.model.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=self.settings.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        seconds = time.perf_counter() - start
        text = self.tokenizer.decode(out[0, ids.shape[1] :], skip_special_tokens=True).strip()
        return text, round(seconds, 3)

    def continuation_logprob(self, context: str, continuation: str, adapter: str | None = None) -> float:
        """Mean log-probability per token of `continuation` after plain-text `context` (no chat template).

        This is how the lm-eval harness scores ARC ("acc_norm"-style length normalisation):
        each answer option is scored as text, so a small model is not reduced to guessing a letter.
        """
        import torch

        ctx = self.tokenizer(context, add_special_tokens=False)["input_ids"]
        cont = self.tokenizer(continuation, add_special_tokens=False)["input_ids"]
        ids = torch.tensor([ctx + cont], device=self.device)
        with self._context(adapter), torch.no_grad():
            logits = self.model(input_ids=ids).logits[0, len(ctx) - 1 : -1]
        logp = torch.log_softmax(logits.float(), dim=-1)
        picked = logp.gather(1, torch.tensor(cont, device=self.device).unsqueeze(1))
        return float(picked.mean())
