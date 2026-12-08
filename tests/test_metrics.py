import pytest

from structured_extraction.metrics import bootstrap, counts, normalize, prf, score
from structured_extraction.schema import Entities


def test_normalize_case_and_whitespace():
    assert normalize("  New   YORK ") == "new york"


def test_counts_are_per_type_multisets():
    gold = Entities(person=["Ada", "Ada", "Alan"], location=["Paris"])
    pred = Entities(person=["ada", "Bob"], organization=["Paris"])
    c = counts(gold, pred)
    assert (c["person"].tp, c["person"].fp, c["person"].fn) == (1, 1, 2)
    assert (c["location"].tp, c["location"].fn) == (0, 1)  # right string, wrong type: no credit
    assert c["organization"].fp == 1


def test_prf_edge_cases():
    assert prf(0, 0, 0) == {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    assert prf(1, 1, 0)["f1"] == pytest.approx(2 / 3)


def test_score_micro_exact_validity_and_cis():
    golds = [Entities(person=["Ada"]), Entities(location=["Paris"]), Entities()]
    preds = [Entities(person=["Ada"]), Entities(), Entities()]
    s = score(golds, preds, [True, False, True], [True, False, True])
    assert s["n"] == 3
    assert s["micro_precision"] == 100.0 and s["micro_recall"] == 50.0
    assert s["micro_f1"]["value"] == pytest.approx(66.67)
    assert s["exact_match"]["value"] == pytest.approx(66.67)
    assert s["valid_json"] == pytest.approx(66.67) and s["valid_schema"] == pytest.approx(66.67)
    assert s["per_type"]["person"] == {"precision": 100.0, "recall": 100.0, "f1": 100.0, "support": 1}
    assert s["micro_f1"]["low"] <= s["micro_f1"]["value"] <= s["micro_f1"]["high"]


def test_bootstrap_is_deterministic():
    rows = list(range(50))
    stat = lambda xs: sum(xs) / len(xs)  # noqa: E731
    assert bootstrap(rows, stat, n=200, seed=1) == bootstrap(rows, stat, n=200, seed=1)
