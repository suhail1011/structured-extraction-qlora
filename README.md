# structured-extraction-qlora

QLoRA fine-tune of a 4B instruct model (Qwen3-4B-Instruct-2507, Unsloth 4-bit) that extracts named entities
from English text into a **Pydantic schema**, evaluated against the untuned model on a held-out test set
with an objective metric. Trains and evaluates on a 6 GB laptop GPU.

Target format (illustration, not model output):

```text
"Marie Curie won the Nobel Prize in Physics while working at the University of Paris."
→ {"person": ["Marie Curie"], "organization": ["University of Paris"], "other": ["Nobel Prize in Physics"], ...}
```

## Task and data

- **Schema** (`schema.py`): `Entities`, one `list[str]` per Few-NERD coarse type: person, organization,
  location, building, art, product, event, other. Unknown keys are rejected (`extra="forbid"`).
- **Data:** [Few-NERD](https://huggingface.co/datasets/DFKI-SLT/few-nerd) (supervised setting, CC BY-SA 4.0),
  pinned to a dataset commit. Seeded subsets: 20,000 training sentences, 300 validation, **1,000 test**.
  Tokens are detokenized into readable text; gold entities are verbatim substrings of their sentence
  (100% of the 2,409 test entities, 99.98% of 51,585 training entities; the rest are label artefacts
  around split HTML entities).
- **Same prompt for both models** (`prompt.py`): the system prompt lists the keys and what each type
  covers, so the zero-shot baseline gets a fair description of the task. Greedy decoding for both.

## Metrics

`metrics.py`, all on the test set:

- **Micro F1** over entity strings, matched per type on case- and whitespace-normalized text (a multiset,
  so repeated mentions count), with a 95% bootstrap CI over sentences
- **Per-type F1**, precision and recall
- **Exact match**: the whole object equals the gold one (with CI)
- **Valid JSON / valid schema rate**: output that fails `Entities.model_validate` counts as no entities

## Results

Run `qwen3-4b-fewnerd-7a66aca89cd7` (9 Dec 2026), 1,000 held-out Few-NERD test sentences, same prompt and
greedy decoding for both models. Percent, with 95% bootstrap intervals. Adapter:
[Suhail1011/qwen3-4b-entity-extraction-lora](https://huggingface.co/Suhail1011/qwen3-4b-entity-extraction-lora).

| Model | Micro F1 | Precision | Recall | Exact match | Valid schema |
|---|---|---|---|---|---|
| Qwen3-4B-Instruct-2507, zero-shot (4-bit) | 53.99 [51.85–56.29] | 50.54 | 57.95 | 20.70 [18.10–23.30] | 99.10 |
| **+ QLoRA adapter** | **77.44 [75.39–79.39]** | 75.74 | 79.20 | **55.50 [52.40–58.50]** | 100.00 |

| Type (gold entities) | Zero-shot F1 | Fine-tuned F1 |
|---|---|---|
| person (507) | 73.98 | 89.39 |
| organization (429) | 51.16 | 71.30 |
| location (694) | 60.99 | 83.91 |
| building (139) | 55.75 | 68.24 |
| art (133) | 56.03 | 82.13 |
| product (127) | 35.90 | 59.76 |
| event (100) | 30.08 | 50.98 |
| other (280) | 28.28 | 69.85 |

The biggest gains are where the label conventions are dataset-specific (`other`: 28 → 70, `art`: 56 → 82);
the zero-shot model already knows what a person is, but not which grab-bag Few-NERD calls "other".

**Training:** 20,000 sentences, 1 epoch (1,250 steps, effective batch 16), LoRA r=16 on all attention and MLP
projections, seed 3407, 2 h 05 min on an NVIDIA RTX 1000 Ada laptop GPU (6 GB). Each 1,000-sentence
evaluation took about 1.6 h at batch 16. PyTorch's peak reserved memory (10.45 GB, most likely during the
in-training validation passes, which hold full-vocabulary logits) exceeded the 6 GB of VRAM, so part of it
spilled into shared system memory under WSL; a smaller `per_device_eval_batch_size` would avoid that.

## Usage

```bash
uv sync --group dev                       # tests only (CPU)
uv sync --extra train --extra demo        # GPU stack: Unsloth, TRL, Gradio
uv run sx validate configs/qwen3-4b-fewnerd.yaml
uv run sx stats configs/qwen3-4b-fewnerd.yaml          # test-set size, verbatim-entity rate
uv run sx run configs/smoke.yaml                       # end to end on tiny subsets, minutes
uv run sx run configs/qwen3-4b-fewnerd.yaml            # baseline eval, QLoRA training, fine-tuned eval, model card
uv run sx publish runs/<run> --config configs/qwen3-4b-fewnerd.yaml   # adapter + card + results to the Hub
uv run sx demo --model runs/<run>/adapter              # Gradio demo (or a Hub repo id)
```

`sx run` writes `runs/<name>-<config hash>/` with `config.yaml`, `results.json`, per-model predictions,
`train_summary.json`, the LoRA adapter and `MODEL_CARD.md`. It resumes: finished stages are skipped, and a
changed config gets a new directory.

## Layout

```text
src/structured_extraction/
  schema.py    Entities (Pydantic) and the type descriptions
  data.py      Few-NERD loading, detokenization, IO tags -> entity spans, seeded subsets
  prompt.py    system prompt and JSON target, shared by baseline and fine-tuned model
  parse.py     raw output -> Entities (tolerates code fences; invalid output = no entities)
  metrics.py   per-type and micro P/R/F1, exact match, validity, bootstrap CIs
  train.py     Unsloth QLoRA + TRL SFT, loss on the assistant answer only
  infer.py     batched greedy generation (4-bit)
  evaluate.py  test-set evaluation -> results.json
  card.py      model card rendered from results.json
  app.py       Gradio demo
  cli.py       sx
```

## License

Code: MIT. Few-NERD: CC BY-SA 4.0. Qwen3-4B-Instruct-2507: Apache 2.0.
