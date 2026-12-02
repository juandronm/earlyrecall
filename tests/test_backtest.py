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
        {
            ("MAKE", "MODEL", "SERVICE BRAKES"): (
                np.arange(n, dtype=np.int32),
                visible,
                np.full(n, 2020),
            )
        },
    )
    monkeypatch.setattr(cluster, "cluster_ids", lambda v: np.zeros(len(v)))  # one cluster

    records = list(run_backtest(corpus, date(2021, 12, 6), date(2022, 1, 17)))
    # one a week fills every 8-week window past MIN_COUNT: each week is a candidate
    assert len(records) == 7 and all(r["volume"] >= 5 for r in records)
    signals = [r for r in records if r["signal"]]
    # the burst fires in its week (Jan 4-10), never before, and stays in the 8-week sum after
    assert [s["as_of"] for s in signals] == ["2022-01-10", "2022-01-17"]
    s = signals[0]
    assert s["expected"] == 8  # one a week for the year before the window
    # only the last 8 weeks' complaints: the burst and the Mondays Nov 22 .. Dec 27
    assert len(s["odinos"]) == 26 and s["volume"] == 26


def test_each_model_year_of_a_cluster_is_scored_on_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 2018: six a week, steady; 2020: one a week, then 20 in the last week; 0: unknown year
    weekly = np.datetime64("2021-01-04") + 7 * np.arange(53)
    days = {2018: np.repeat(weekly, 6), 2020: np.append(weekly, [weekly[-1]] * 20)}
    days[0] = np.repeat(weekly, 2)
    visible = np.concatenate(list(days.values())).astype("datetime64[D]")
    years = np.repeat(list(days), [len(d) for d in days.values()])
    order = np.argsort(visible, kind="stable")
    n = len(visible)
    corpus = Corpus(
        np.array([f"O{i:03d}" for i in range(n)], dtype=object),
        np.zeros((n, EMBED_DIM), dtype=np.float16),
        {
            ("MAKE", "MODEL", "SERVICE BRAKES"): (
                np.arange(n, dtype=np.int32),
                visible[order],
                years[order],
            )
        },
    )
    monkeypatch.setattr(cluster, "cluster_ids", lambda v: np.zeros(len(v)))  # one cluster

    records = list(run_backtest(corpus, date(2022, 1, 3), date(2022, 1, 3)))
    by_year = {r["model_year"]: r for r in records}
    assert sorted(by_year) == [2018, 2020]  # the unknown year is not a candidate
    assert by_year[2020]["signal"] and not by_year[2018]["signal"]
    assert by_year[2018]["volume"] == 48 and by_year[2020]["volume"] == 28
    mine = {f"O{i:03d}" for i in range(n) if years[order][i] == 2020}
    assert len(by_year[2020]["odinos"]) == 28 and set(by_year[2020]["odinos"]) <= mine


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


def test_summarize_lists_the_reachable_known_recalls() -> None:
    recalls = [
        _recall("19V645000", date(2022, 3, 7)),  # caught
        _recall("23V162000", date(2022, 6, 6), year=2015),  # missed
        _recall("20V012000", date(2021, 6, 7)),  # reported before the window: not reachable
        _recall("22V001", date(2022, 3, 7)),  # not in the list
    ]
    _, report = summarize(
        [_signal("2022-01-10")], recalls, _years, date(2022, 1, 10), date(2022, 1, 10)
    )
    assert [(k["campaign_no"], k["hit"], k["lead_weeks"]) for k in report["known_recalls"]] == [
        ("19V645000", True, 8),
        ("23V162000", False, None),
    ]
    assert report["known_recalls"][0]["defect"] == "GM brake power assist"


def test_base_rate_matches_signal_volume() -> None:
    # busy groups get more recalls: the signal must be compared with candidates of its size
    recalls = [_recall("22V001", date(2022, 3, 7))]
    hit_big = {**_signal("2022-01-10"), "volume": 40}
    candidates = [
        hit_big,
        {**_signal("2022-01-10"), "model": "OTHER", "volume": 40},  # same bin, no recall
        {**_signal("2022-01-10"), "model": "SMALL", "volume": 5},  # other bin: ignored
    ]
    _, report = summarize(
        [hit_big], recalls, _years, date(2022, 1, 10), date(2022, 1, 10), candidates
    )
    assert report["precision"] == 1.0 and report["base_precision"] == 0.5
    assert report["lift"] == 2.0 and report["candidates"] == 3


def test_no_candidates_no_base_rate() -> None:
    _, report = summarize([_signal("2022-01-10")], [], _years, date(2022, 1, 10), date(2022, 1, 10))
    assert report["base_precision"] is None and report["lift"] is None
