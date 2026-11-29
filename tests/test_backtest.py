from datetime import date, timedelta

import numpy as np
import pytest

from earlyrecall.backtest import MAX_LEAD, match_recalls, run_backtest, summarize
from earlyrecall.db import EMBED_DIM
from earlyrecall.enrich import cluster
from earlyrecall.enrich.cluster import Corpus

pytest.importorskip("scipy")


def test_burst_is_flagged_in_its_week_and_never_before(monkeypatch: pytest.MonkeyPatch) -> None:
    # one complaint every Monday of 2021, then 20 on Wed 2022-01-05
    weekly = np.datetime64("2021-01-04") + 7 * np.arange(52)
    burst = np.full(20, np.datetime64("2022-01-05"))
    visible = np.concatenate([weekly, burst]).astype("datetime64[D]")
    n = len(visible)
    corpus = Corpus(
        np.array([f"O{i:02d}" for i in range(n)], dtype=object),
        np.zeros((n, EMBED_DIM), dtype=np.float16),
        {("MAKE", "MODEL", "SERVICE BRAKES"): (np.arange(n, dtype=np.int32), visible)},
    )
    monkeypatch.setattr(cluster, "cluster_ids", lambda v: np.zeros(len(v)))  # one cluster

    signals = list(run_backtest(corpus, date(2021, 12, 6), date(2022, 1, 17)))
    assert [s["as_of"] for s in signals] == ["2022-01-10"]  # the week of Jan 4-10 holds the burst
    (s,) = signals
    assert s["actual"] == 20 and s["expected"] == 1 and len(s["odinos"]) == n


def _signal(as_of: str, odinos: list[str] | None = None) -> dict[str, object]:
    return {
        "as_of": as_of,
        "make": "MAKE",
        "model": "MODEL",
        "component": "SERVICE BRAKES",
        "odinos": odinos or ["O1"],
    }


def _recall(
    campaign: str,
    reported: date,
    year: int = 2020,
    component: str = "SERVICE BRAKES, HYDRAULIC:ANTILOCK",
    influenced_by: str = "MFR",
    size: int | None = None,
) -> dict[str, object]:
    return {
        "campaign_no": campaign,
        "make": "MAKE",
        "model": "MODEL",
        "model_year": year,
        "component": component,
        "received_date": reported,
        "influenced_by": influenced_by,
        "potentially_affected": size,
    }


def _years(signal: dict[str, object]) -> set[int]:
    return {2020}


def test_match_keeps_earliest_signal_once_per_campaign() -> None:
    signals = [_signal("2022-01-10"), _signal("2022-02-07")]
    # two rows of one campaign (old NHTSA component name), plus a recall for another year
    recalls = [
        _recall("22V001", date(2022, 3, 7)),
        _recall("22V001", date(2022, 3, 7)),
        _recall("22V002", date(2022, 3, 7), year=2015),
    ]
    (m,) = match_recalls(signals, recalls, _years)
    assert m["campaign_no"] == "22V001" and m["signal_as_of"] == "2022-01-10"
    assert m["lead_weeks"] == 8


def test_signal_on_or_after_report_date_or_too_early_is_not_a_match() -> None:
    reported = date(2022, 3, 7)
    too_early = (reported - timedelta(weeks=MAX_LEAD, days=1)).isoformat()
    signals = [_signal(reported.isoformat()), _signal("2022-04-04"), _signal(too_early)]
    assert match_recalls(signals, [_recall("22V001", reported)], _years) == []


def test_other_component_is_not_a_match() -> None:
    recalls = [_recall("22V001", date(2022, 3, 7), component="AIR BAGS")]
    assert match_recalls([_signal("2022-01-10")], recalls, _years) == []


def test_summarize_counts_recall_lead_and_false_alarms() -> None:
    signals = [
        _signal("2022-01-10"),  # earliest before 22V001
        _signal("2022-02-07"),  # also before 22V001: late, but not a false alarm
        {**_signal("2022-01-10"), "model": "OTHER"},  # precedes no recall
    ]
    recalls = [
        _recall("22V001", date(2022, 3, 7)),
        _recall("22V002", date(2022, 6, 6), year=2015),  # reachable, missed
        _recall("21V001", date(2021, 6, 7)),  # reported before the window: not reachable
    ]
    matches, report = summarize(signals, recalls, _years, date(2022, 1, 10), date(2022, 2, 7))
    assert [m["campaign_no"] for m in matches] == ["22V001"]
    assert report["weeks"] == 5 and report["recalls_reachable"] == 2
    assert report["recall"] == 0.5 and report["median_lead_weeks"] == 8
    assert report["false_alarms"] == 1 and report["false_alarms_per_week"] == 0.2


def test_summarize_odi_sanity_set() -> None:
    recalls = [
        _recall("22V001", date(2022, 3, 7), influenced_by="ODI", size=100),  # caught
        _recall("22V002", date(2022, 6, 6), year=2015, influenced_by="ODI", size=900),  # missed
        _recall("22V003", date(2022, 6, 6), year=2015),  # manufacturer's own: not in the set
    ]
    _, report = summarize(
        [_signal("2022-01-10")], recalls, _years, date(2022, 1, 10), date(2022, 1, 10)
    )
    assert report["odi_reachable"] == 2 and report["odi_recall"] == 0.5
    assert [(o["campaign_no"], o["hit"], o["lead_weeks"]) for o in report["odi_largest"]] == [
        ("22V002", False, None),
        ("22V001", True, 8),
    ]


def test_chance_with_one_signal_equals_real_recall() -> None:
    # one signal: every shuffle is the identity, so chance must reproduce the real numbers
    recalls = [_recall("22V001", date(2022, 3, 7)), _recall("22V002", date(2022, 6, 6), year=2015)]
    _, report = summarize(
        [_signal("2022-01-10")], recalls, _years, date(2022, 1, 10), date(2022, 1, 10)
    )
    assert report["chance_recall"] == report["recall"] == 0.5
    assert report["chance_hit_signals"] == report["hit_signals"] == 1
