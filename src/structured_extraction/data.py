"""Few-NERD (supervised setting) as text -> Entities examples, with a pinned revision and seeded subsets."""

from __future__ import annotations

import html
import random
import re
from dataclasses import dataclass

from .schema import ENTITY_TYPES, Entities

DATASET_ID = "DFKI-SLT/few-nerd"
DATASET_CONFIG = "supervised"
# Coarse tag ids of the `ner_tags` column.
TAG_NAMES = ("O", "art", "building", "event", "location", "organization", "other", "person", "product")

_ATTACH_LEFT = re.compile(r"[.,;:!?%)\]}]+|'s|n't|'re|'ve|'ll|'d|'m")
_ATTACH_RIGHT = frozenset("([{$")
_QUOTES = {"``": '"', "''": '"'}
_ENTITY = re.compile(r"& ?(amp|quot|lt|gt|apos)(?:;|\b)")  # also when a span cuts off the ";"


def detokenize(tokens: list[str]) -> str:
    """Join Few-NERD tokens into readable text: no space before closing punctuation or after opening brackets,
    paired double quotes (from LaTeX-style `` and ''), and HTML entities split by the tokenizer decoded."""
    out, open_quote, glue = "", False, True
    for raw in tokens:
        tok = _QUOTES.get(raw, raw)
        if tok == '"':
            out += '"' if open_quote or glue else ' "'
            glue, open_quote = not open_quote, not open_quote
            continue
        out += tok if glue or _ATTACH_LEFT.fullmatch(tok) else " " + tok
        glue = tok in _ATTACH_RIGHT
    return _ENTITY.sub(lambda m: html.unescape(f"&{m.group(1)};"), out)


def spans(tokens: list[str], tags: list[int]) -> list[tuple[str, str]]:
    """(type, text) for each run of consecutive tokens with the same non-O tag (Few-NERD uses IO tagging)."""
    out: list[tuple[str, str]] = []
    start = None
    for i, tag in enumerate([*tags, 0]):
        if start is not None and (i == len(tags) or tag != tags[start]):
            out.append((TAG_NAMES[tags[start]], detokenize(tokens[start:i])))
            start = None
        if i < len(tags) and tag != 0 and start is None:
            start = i
    return out


@dataclass(frozen=True)
class Example:
    id: str
    text: str
    entities: Entities


def to_example(row: dict) -> Example:
    found: dict[str, list[str]] = {t: [] for t in ENTITY_TYPES}
    for kind, text in spans(row["tokens"], row["ner_tags"]):
        found[kind].append(text)
    return Example(id=str(row["id"]), text=detokenize(row["tokens"]), entities=Entities(**found))


def sample_indices(n_total: int, n: int | None, seed: int) -> list[int]:
    """A seeded random subset of row indices (all rows, shuffled, if n is None or too large)."""
    idx = list(range(n_total))
    random.Random(seed).shuffle(idx)
    return sorted(idx[:n] if n is not None else idx)


def load_examples(split: str, n: int | None, seed: int, revision: str) -> list[Example]:  # pragma: no cover
    from datasets import load_dataset

    ds = load_dataset(DATASET_ID, DATASET_CONFIG, split=split, revision=revision)
    return [to_example(ds[i]) for i in sample_indices(len(ds), n, seed)]
