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


def test_encode_decode_multilabel() -> None:
    from evals.train_classifier import decode, encode

    vocab = ["AIR BAGS", "ENGINE", "SEV:CRASH", "SEV:FIRE"]
    assert encode(["ENGINE", "SEV:FIRE"], vocab) == [0.0, 1.0, 0.0, 1.0]
    assert decode([0.9, 0.6, 0.7, 0.1], vocab) == {"AIR BAGS", "ENGINE", "SEV:CRASH"}
    # no component passes the threshold: fall back to the most likely one, keep severity
    assert decode([0.2, 0.4, 0.8, 0.1], vocab) == {"ENGINE", "SEV:CRASH"}
