"""Model card rendered only from a run's results.json, train_summary.json and config."""

from __future__ import annotations

from .config import Config
from .schema import ENTITY_TYPES

REPO_URL = "https://github.com/suhail1011/structured-extraction-qlora"


def _ci(m: dict) -> str:
    return f"{m['value']:.2f} [{m['low']:.2f}–{m['high']:.2f}]"


def render_card(cfg: Config, results: dict, train_summary: dict | None) -> str:
    base, ft = results["models"]["base"], results["models"]["finetuned"]
    bm, fm = base["metrics"], ft["metrics"]
    t = cfg.train
    rows = "\n".join(
        f"| {name} | {m['micro_f1']['value']:.2f} [{m['micro_f1']['low']:.2f}–{m['micro_f1']['high']:.2f}] | "
        f"{m['micro_precision']:.2f} | {m['micro_recall']:.2f} | {_ci(m['exact_match'])} | {m['valid_schema']:.2f} |"
        for name, m in [(f"`{t.base_model}` (zero-shot)", bm), ("**this adapter**", fm)]
    )
    per_type = "\n".join(
        f"| {k} | {bm['per_type'][k]['support']} | {bm['per_type'][k]['f1']:.2f} | {fm['per_type'][k]['f1']:.2f} |"
        for k in ENTITY_TYPES
    )
    training = ""
    if train_summary:
        gpu_gb, peak = train_summary.get("gpu_memory_gb"), train_summary["peak_vram_gb"]
        gpu = f"{train_summary['gpu']} ({gpu_gb:g} GB)" if gpu_gb else train_summary["gpu"]
        memory = f"- PyTorch peak reserved memory: {peak:g} GB"
        if gpu_gb and peak > gpu_gb:
            memory += ", more than the GPU has; the excess spilled into shared system memory under WSL"
        training = (
            f"- Steps: {train_summary['steps']}, final train loss {train_summary['train_loss']:.4f}, "
            f"{train_summary['seconds'] / 60:.0f} min on {gpu}\n{memory}\n"
        )
    return f"""---
base_model: {t.base_model}
library_name: peft
license: apache-2.0
datasets: [DFKI-SLT/few-nerd]
language: [en]
pipeline_tag: text-generation
tags: [unsloth, qlora, lora, named-entity-recognition, structured-output, json, information-extraction]
model-index:
- name: {cfg.publish.repo_id.split("/")[-1]}
  results:
  - task: {{type: token-classification, name: Entity extraction to JSON}}
    dataset: {{type: DFKI-SLT/few-nerd, name: Few-NERD supervised (coarse types), split: test}}
    metrics:
    - {{type: f1, value: {fm["micro_f1"]["value"]}, name: Micro F1 (entity strings)}}
    - {{type: exact_match, value: {fm["exact_match"]["value"]}, name: Exact match (whole object)}}
---

# {cfg.publish.repo_id.split("/")[-1]}

LoRA adapter (QLoRA, Unsloth) for `{t.base_model}` that extracts named entities from English text into a
fixed JSON schema: one list of verbatim strings per Few-NERD coarse type ({", ".join(ENTITY_TYPES)}).
Code, tests and the evaluation: {REPO_URL}

## Results

Few-NERD (supervised) test set, a fixed random subset of {fm["n"]} sentences (seed {cfg.data.seed}, dataset
revision `{cfg.data.revision[:7]}`). Both models get the same system prompt and greedy decoding; output
that is not valid JSON for the schema counts as no entities. Percent, with 95% bootstrap intervals.

| Model | Micro F1 | Precision | Recall | Exact match | Valid schema |
|---|---|---|---|---|---|
{rows}

Per-type F1:

| Type | Gold entities | Zero-shot | This adapter |
|---|---|---|---|
{per_type}

Matching is on case- and whitespace-normalized strings per type (a multiset, so repeated mentions count).

## Training

- Data: {cfg.data.n_train} Few-NERD training sentences (seeded sample), loss on the JSON answer only
- QLoRA: 4-bit base, LoRA r={t.lora_r}, alpha={t.lora_alpha}, dropout={t.lora_dropout} on all attention and MLP
  projections; lr {t.learning_rate}, {t.epochs:g} epoch(s), batch {t.batch_size} × {t.gradient_accumulation_steps}
  accumulation, AdamW 8-bit, linear schedule, warmup {t.warmup_ratio}, seed {t.seed}
{training}
## Usage

```python
from unsloth import FastLanguageModel
model, tokenizer = FastLanguageModel.from_pretrained("{cfg.publish.repo_id}", load_in_4bit=True)
```

Use the system prompt from `structured_extraction.prompt` (the model was trained with it) and parse the reply
with `structured_extraction.parse`, or run the Gradio demo from the repository.

## Limitations

- Few-NERD is Wikipedia text; expect lower quality on other domains.
- Few-NERD uses IO tagging, so two adjacent entities of the same type appear as one span in the labels.
- Trained and evaluated on single sentences, not documents.

Dataset: Few-NERD (Ding et al., 2021), CC BY-SA 4.0. Base model: Apache 2.0.
"""
