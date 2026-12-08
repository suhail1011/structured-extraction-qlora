"""Evaluate a model on the pinned test subset; results.json accumulates one entry per model label."""

from __future__ import annotations

import json
import time
from pathlib import Path

from .config import Config
from .data import Example
from .metrics import score
from .parse import parse


def evaluate_outputs(examples: list[Example], outputs: list[str]) -> tuple[dict, list[dict]]:
    parsed = [parse(o) for o in outputs]
    metrics = score(
        [e.entities for e in examples],
        [p.entities for p in parsed],
        [p.valid_json for p in parsed],
        [p.valid_schema for p in parsed],
    )
    rows = [
        {"id": e.id, "text": e.text, "gold": e.entities.model_dump(), "output": o, "valid_schema": p.valid_schema}
        for e, o, p in zip(examples, outputs, parsed, strict=True)
    ]
    return metrics, rows


def evaluate_model(  # pragma: no cover - needs a GPU
    cfg: Config, label: str, model_ref: str, revision: str | None, test_set: list[Example], run_dir: Path
) -> dict:
    from .infer import generate, load

    model, tokenizer = load(model_ref, cfg.train.max_seq_length, revision)
    t0 = time.time()
    outputs = generate(model, tokenizer, [e.text for e in test_set], cfg.eval.batch_size, cfg.eval.max_new_tokens)
    seconds = round(time.time() - t0, 1)
    metrics, rows = evaluate_outputs(test_set, outputs)
    with (run_dir / f"predictions-{label}.jsonl").open("w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    entry = {"model": model_ref, "revision": revision, "seconds": seconds, "metrics": metrics}
    path = run_dir / "results.json"
    results = json.loads(path.read_text()) if path.exists() else {"models": {}}
    results["models"][label] = entry
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    return entry
