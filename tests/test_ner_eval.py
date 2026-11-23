import pytest

from evals.ner_eval import fill_offsets, gold_spans, span_f1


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


def test_gold_spans_rejects_offsets_that_miss_the_text() -> None:
    row = {"odino": "1", "text": "the brake failed", "entities": []}
    row["entities"] = [{"start": 4, "end": 9, "label": "vehicle component", "text": "brake"}]
    assert gold_spans(row) == {(4, 9, "vehicle component")}
    row["entities"][0]["end"] = 10  # off by one
    with pytest.raises(SystemExit, match="odino 1"):
        gold_spans(row)


def test_fill_offsets_skips_taken_occurrences() -> None:
    row = {
        "odino": "1",
        "text": "brakes failed, then brake failed again",
        "entities": [
            {"start": 0, "end": 6, "label": "vehicle component", "text": "brakes"},
            {"label": "vehicle component", "text": "brake"},  # whole word: not inside "brakes"
            {"label": "failure mode", "text": "failed again"},
        ],
    }
    fill_offsets(row)
    assert gold_spans(row) == {
        (0, 6, "vehicle component"),
        (20, 25, "vehicle component"),
        (26, 38, "failure mode"),
    }
    row["entities"].append({"label": "vehicle component", "text": "brake"})  # no 2nd free "brake"
    with pytest.raises(SystemExit, match="no free 'brake'"):
        fill_offsets(row)
