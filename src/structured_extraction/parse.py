"""Turn raw model output into Entities. Output that is not valid JSON for the schema counts as no entities."""

from __future__ import annotations

import json
from dataclasses import dataclass

from pydantic import ValidationError

from .schema import Entities


@dataclass(frozen=True)
class Parsed:
    entities: Entities
    valid_json: bool
    valid_schema: bool


def parse(output: str) -> Parsed:
    """Take the outermost {...} (tolerating code fences or a preamble), then validate it against the schema."""
    start, end = output.find("{"), output.rfind("}")
    if start == -1 or end < start:
        return Parsed(Entities(), False, False)
    try:
        data = json.loads(output[start : end + 1])
    except json.JSONDecodeError:
        return Parsed(Entities(), False, False)
    try:
        return Parsed(Entities.model_validate(data), True, True)
    except ValidationError:
        return Parsed(Entities(), True, False)
