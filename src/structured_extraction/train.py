"""QLoRA fine-tuning with Unsloth + TRL; the loss covers only the assistant's JSON answer."""

from __future__ import annotations

import json
import time
from pathlib import Path

from .config import Config
from .data import Example
from .prompt import strip_empty_think, training_messages


def train(cfg: Config, train_set: list[Example], val_set: list[Example], out_dir: Path) -> Path:  # pragma: no cover
    from unsloth import FastLanguageModel  # isort: skip  (must be imported before transformers/trl)
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth.chat_templates import train_on_responses_only

    t = cfg.train
    kwargs = {"revision": t.base_model_revision} if t.base_model_revision else {}
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=t.base_model, max_seq_length=t.max_seq_length, load_in_4bit=True, **kwargs
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=t.lora_r,
        lora_alpha=t.lora_alpha,
        lora_dropout=t.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=t.seed,
    )

    def to_text(examples: list[Example]) -> Dataset:
        return Dataset.from_list(
            [
                {
                    "text": strip_empty_think(
                        tokenizer.apply_chat_template(training_messages(e.text, e.entities), tokenize=False)
                    )
                }
                for e in examples
            ]
        )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=to_text(train_set),
        eval_dataset=to_text(val_set),
        args=SFTConfig(
            output_dir=str(out_dir / "checkpoints"),
            dataset_text_field="text",
            max_length=t.max_seq_length,
            per_device_train_batch_size=t.batch_size,
            per_device_eval_batch_size=t.batch_size,
            gradient_accumulation_steps=t.gradient_accumulation_steps,
            num_train_epochs=t.epochs,
            learning_rate=t.learning_rate,
            warmup_ratio=t.warmup_ratio,
            weight_decay=t.weight_decay,
            lr_scheduler_type="linear",
            optim="adamw_8bit",
            logging_steps=25,
            eval_strategy="steps",
            eval_steps=t.eval_steps,
            save_strategy="no",
            seed=t.seed,
            report_to="none",
        ),
    )
    trainer = train_on_responses_only(
        trainer, instruction_part="<|im_start|>user\n", response_part="<|im_start|>assistant\n"
    )
    t0 = time.time()
    stats = trainer.train()
    adapter = out_dir / "adapter"
    model.save_pretrained(adapter)
    tokenizer.save_pretrained(adapter)
    import torch

    summary = {
        "seconds": round(time.time() - t0, 1),
        "train_loss": stats.training_loss,
        "steps": stats.global_step,
        "log_history": trainer.state.log_history,
        "gpu": torch.cuda.get_device_name(0),
        "peak_vram_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
        "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    return adapter
