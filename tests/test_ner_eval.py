import pytest

from evals.ner_eval import span_f1


def test_span_f1_exact_match_only() -> None:
    gold = [{(0, 5, "injury"), (10, 15, "failure mode")}]
    pred = [{(0, 5, "injury"), (10, 14, "failure mode"), (20, 25, "injury")}]
    s = span_f1(gold, pred)
    assert s["all"]["precision"] == pytest.approx(1 / 3)
    assert s["all"]["recall"] == pytest.approx(1 / 2)
    assert s["injury"] == {
        "precision": 0.5,
        "recall": 1.0,
        "f1": pytest.approx(2 / 3),
        "support": 1,
    }
    assert s["failure mode"]["f1"] == 0.0
    assert s["driving condition"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
