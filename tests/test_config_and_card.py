from pathlib import Path

import pytest
from pydantic import ValidationError

from structured_extraction.card import render_card
from structured_extraction.config import load_config
from structured_extraction.data import Example
from structured_extraction.evaluate import evaluate_outputs
from structured_extraction.schema import Entities

CONFIGS = Path(__file__).parents[1] / "configs"


def test_configs_load_and_hash_is_stable():
    cfg = load_config(CONFIGS / "qwen3-4b-fewnerd.yaml")
    assert cfg.data.revision and cfg.train.seed == 3407
    assert cfg.config_hash() == load_config(CONFIGS / "qwen3-4b-fewnerd.yaml").config_hash()
    assert cfg.config_hash() != load_config(CONFIGS / "smoke.yaml").config_hash()


def test_unknown_config_keys_are_rejected(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("name: x\ndata: {revision: abc, typo: 1}\npublish: {repo_id: a/b}\n")
    with pytest.raises(ValidationError):
        load_config(p)


def test_card_is_rendered_from_results():
    cfg = load_config(CONFIGS / "qwen3-4b-fewnerd.yaml")
    examples = [Example("1", "Ada met Alan in Paris.", Entities(person=["Ada", "Alan"], location=["Paris"]))]
    base, _ = evaluate_outputs(examples, ["I think: Ada"])
    ft, rows = evaluate_outputs(examples, ['{"person": ["Ada", "Alan"], "location": ["Paris"]}'])
    assert rows[0]["valid_schema"] and ft["micro_f1"]["value"] == 100.0 and base["micro_f1"]["value"] == 0.0
    results = {"models": {"base": {"metrics": base}, "finetuned": {"metrics": ft}}}
    summary = {"steps": 10, "train_loss": 0.5, "seconds": 600, "gpu": "GPU", "peak_vram_gb": 5.1}
    card = render_card(cfg, results, summary)
    assert card.startswith("---\nbase_model: unsloth/Qwen3-4B-Instruct-2507")
    assert "| **this adapter** | 100.00" in card and "value: 100.0, name: Micro F1" in card
    assert "10 min on GPU" in card and "seed 3407" in card and "spilled" not in card
    spilled = render_card(cfg, results, {**summary, "peak_vram_gb": 10.5, "gpu_memory_gb": 6.0})
    assert "on GPU (6 GB)" in spilled and "peak reserved memory: 10.5 GB, more than the GPU has" in spilled
