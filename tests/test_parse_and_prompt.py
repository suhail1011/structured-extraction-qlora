import json

from structured_extraction.parse import parse
from structured_extraction.prompt import SYSTEM_PROMPT, messages, target, training_messages
from structured_extraction.schema import ENTITY_TYPES, Entities


def test_prompt_names_every_schema_key():
    assert all(f"- {t}:" in SYSTEM_PROMPT for t in ENTITY_TYPES)
    assert [m["role"] for m in messages("x")] == ["system", "user"]


def test_target_round_trips_through_parse():
    e = Entities(person=["Marie Curie"], location=["Paris"])
    assert json.loads(target(e))["person"] == ["Marie Curie"]
    p = parse(target(e))
    assert p.valid_json and p.valid_schema and p.entities == e
    assert training_messages("t", e)[-1] == {"role": "assistant", "content": target(e)}


def test_parse_tolerates_code_fences_and_preamble():
    p = parse('Sure:\n```json\n{"person": ["Ada Lovelace"]}\n```')
    assert p.valid_schema and p.entities.person == ["Ada Lovelace"] and p.entities.location == []


def test_invalid_output_counts_as_no_entities():
    for raw, valid_json in [
        ("no json here", False),
        ('{"person": ["A"', False),
        ('{"people": ["A"]}', True),
        ('{"person": "A"}', True),
    ]:
        p = parse(raw)
        assert not p.valid_schema and p.valid_json is valid_json and p.entities == Entities()


def test_empty_think_block_is_removed_from_training_text():
    from structured_extraction.prompt import strip_empty_think

    rendered = '<|im_start|>assistant\n<think>\n\n</think>\n\n{"person":[]}<|im_end|>\n'
    assert strip_empty_think(rendered) == '<|im_start|>assistant\n{"person":[]}<|im_end|>\n'
