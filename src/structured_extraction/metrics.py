"""Entity-level precision / recall / F1 per type and micro-averaged, exact match, validity, bootstrap CIs."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass

from .schema import ENTITY_TYPES, Entities


def normalize(s: str) -> str:
    return " ".join(s.split()).casefold()


@dataclass(frozen=True)
class Counts:
    tp: int
    fp: int
    fn: int


def counts(gold: Entities, pred: Entities) -> dict[str, Counts]:
    """Per-type multiset matching of normalized strings: a duplicate only counts if it occurs twice in gold."""
    out = {}
    g, p = gold.by_type(), pred.by_type()
    for t in ENTITY_TYPES:
        gc, pc = Counter(map(normalize, g[t])), Counter(map(normalize, p[t]))
        tp = sum((gc & pc).values())
        out[t] = Counts(tp, sum(pc.values()) - tp, sum(gc.values()) - tp)
    return out


def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _micro_f1(rows: list[dict[str, Counts]]) -> float:
    tp = sum(c.tp for r in rows for c in r.values())
    fp = sum(c.fp for r in rows for c in r.values())
    fn = sum(c.fn for r in rows for c in r.values())
    return prf(tp, fp, fn)["f1"]


def _exact(rows: list[dict[str, Counts]]) -> float:
    return sum(all(c.fp == 0 and c.fn == 0 for c in r.values()) for r in rows) / len(rows)


def bootstrap(rows: list, stat, n: int = 1000, seed: int = 0) -> tuple[float, float]:  # type: ignore[no-untyped-def]
    """95% percentile interval of `stat` over examples resampled with replacement."""
    rng = random.Random(seed)
    values = sorted(stat(rng.choices(rows, k=len(rows))) for _ in range(n))
    return values[int(0.025 * n)], values[int(0.975 * n) - 1]


def score(golds: list[Entities], preds: list[Entities], valid_json: list[bool], valid_schema: list[bool]) -> dict:
    """All metrics in percent; micro F1 and exact match with 95% bootstrap CIs."""
    rows = [counts(g, p) for g, p in zip(golds, preds, strict=True)]
    per_type = {}
    for t in ENTITY_TYPES:
        c = [r[t] for r in rows]
        m = prf(sum(x.tp for x in c), sum(x.fp for x in c), sum(x.fn for x in c))
        per_type[t] = {**{k: round(100 * v, 2) for k, v in m.items()}, "support": sum(x.tp + x.fn for x in c)}
    tp = sum(c.tp for r in rows for c in r.values())
    fp = sum(c.fp for r in rows for c in r.values())
    fn = sum(c.fn for r in rows for c in r.values())
    micro = prf(tp, fp, fn)
    f1_lo, f1_hi = bootstrap(rows, _micro_f1)
    em_lo, em_hi = bootstrap(rows, _exact)
    pct = lambda x: round(100 * x, 2)  # noqa: E731
    return {
        "n": len(rows),
        "micro_f1": {"value": pct(micro["f1"]), "low": pct(f1_lo), "high": pct(f1_hi)},
        "micro_precision": pct(micro["precision"]),
        "micro_recall": pct(micro["recall"]),
        "exact_match": {"value": pct(_exact(rows)), "low": pct(em_lo), "high": pct(em_hi)},
        "valid_json": pct(sum(valid_json) / len(rows)),
        "valid_schema": pct(sum(valid_schema) / len(rows)),
        "per_type": per_type,
    }
