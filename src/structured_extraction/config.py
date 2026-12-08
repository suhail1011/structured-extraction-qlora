"""Run configuration, validated with Pydantic and loaded from YAML."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataConfig(_Strict):
    revision: str  # dataset commit on the Hub; pinned so the test set never silently changes
    n_train: int = 20000
    n_val: int = 300
    n_test: int = 1000
    seed: int = 42


class TrainConfig(_Strict):
    base_model: str = "unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit"
    base_model_revision: str | None = None
    max_seq_length: int = 512
    lora_r: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    learning_rate: float = 2e-4
    epochs: float = 1.0
    batch_size: int = 8
    gradient_accumulation_steps: int = 2
    warmup_ratio: float = 0.03
    weight_decay: float = 0.01
    eval_steps: int = 250
    seed: int = 3407


class EvalConfig(_Strict):
    batch_size: int = 16
    max_new_tokens: int = 256


class PublishConfig(_Strict):
    repo_id: str


class Config(_Strict):
    name: str
    data: DataConfig
    train: TrainConfig = TrainConfig()
    eval: EvalConfig = EvalConfig()
    publish: PublishConfig

    def config_hash(self) -> str:
        return hashlib.sha256(json.dumps(self.model_dump(), sort_keys=True).encode()).hexdigest()[:12]


def load_config(path: str | Path) -> Config:
    return Config.model_validate(yaml.safe_load(Path(path).read_text()))
