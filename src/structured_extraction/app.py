"""Gradio demo: paste text, get the validated Entities JSON."""

from __future__ import annotations

from .parse import parse

EXAMPLES = [
    "Marie Curie won the Nobel Prize in Physics in 1903 while working at the University of Paris.",
    "The Boeing 747 landed at Heathrow Airport after the 2012 Summer Olympics in London.",
]


def extract(model, tokenizer, text: str) -> dict:  # type: ignore[no-untyped-def]  # pragma: no cover
    from .infer import generate

    raw = generate(model, tokenizer, [text], batch_size=1, max_new_tokens=256)[0]
    parsed = parse(raw)
    return {"entities": parsed.entities.model_dump(), "valid_schema": parsed.valid_schema, "raw": raw}


def launch(model_ref: str, share: bool = False) -> None:  # pragma: no cover - UI
    import gradio as gr

    from .infer import load

    model, tokenizer = load(model_ref, max_seq_length=512)
    demo = gr.Interface(
        fn=lambda text: extract(model, tokenizer, text),
        inputs=gr.Textbox(lines=4, label="Text"),
        outputs=gr.JSON(label="Entities"),
        examples=EXAMPLES,
        title="Entity extraction to a Pydantic schema (Qwen3-4B + QLoRA)",
    )
    demo.launch(share=share)
