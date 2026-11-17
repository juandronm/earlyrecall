import pytest

from evals import classify_baseline
from evals.classify_baseline import score


def test_score_sets_and_min_support(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(classify_baseline, "MIN_SUPPORT", 2)
    gold = [{"A"}, {"A", "B"}, {"B"}, {"C"}]
    pred = [{"A"}, {"A"}, {"A"}, {"C"}]
    r = score(gold, pred)
    # A: tp 2, fp 1, fn 0 -> 0.8. B: tp 0 -> 0.0. C has support 1, so it is not in macro-F1.
    assert r["per_label_f1"] == {"A": 0.8, "B": 0.0}
    assert r["macro_f1"] == 0.4
    assert r["unscored_labels"] == ["C"]
    # micro: tp 3, fp 1, fn 2 -> 6/9
    assert r["micro_f1"] == pytest.approx(0.6667)
    assert r["hit_rate"] == 0.75
