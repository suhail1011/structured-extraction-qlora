"""Batched greedy generation with Unsloth (4-bit). Works for the base model and for a saved LoRA adapter."""

from __future__ import annotations

from .prompt import messages


def load(model_ref: str, max_seq_length: int, revision: str | None = None):  # pragma: no cover - needs a GPU
    from unsloth import FastLanguageModel

    kwargs = {"revision": revision} if revision else {}
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_ref, max_seq_length=max_seq_length, load_in_4bit=True, **kwargs
    )
    FastLanguageModel.for_inference(model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def generate(model, tokenizer, texts: list[str], batch_size: int, max_new_tokens: int, log_every: int = 10):  # type: ignore[no-untyped-def]  # pragma: no cover
    import time

    import torch

    out: list[str] = []
    t0 = time.time()
    for b, i in enumerate(range(0, len(texts), batch_size)):
        prompts = [
            tokenizer.apply_chat_template(messages(t), add_generation_prompt=True, tokenize=False)
            for t in texts[i : i + batch_size]
        ]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
        out += tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
        if b % log_every == 0 or len(out) == len(texts):
            rate = len(out) / (time.time() - t0)
            print(f"[gen] {len(out)}/{len(texts)} ({rate:.2f}/s)", flush=True)
    return out
