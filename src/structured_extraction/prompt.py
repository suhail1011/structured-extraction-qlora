"""The prompt and target format, shared by the baseline and the fine-tuned model so the comparison is fair."""

from __future__ import annotations

from .schema import DESCRIPTIONS, Entities

SYSTEM_PROMPT = (
    "Extract the named entities mentioned in the user's text. Reply with only a JSON object with exactly "
    "these keys, each a list of entity strings copied verbatim from the text, in order of appearance "
    "(an empty list if there are none):\n" + "\n".join(f"- {name}: {desc}" for name, desc in DESCRIPTIONS.items())
)


def messages(text: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}]


def target(entities: Entities) -> str:
    return entities.model_dump_json()


def training_messages(text: str, entities: Entities) -> list[dict[str, str]]:
    return [*messages(text), {"role": "assistant", "content": target(entities)}]
