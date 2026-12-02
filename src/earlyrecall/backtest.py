"""Backtest: replay history one week at a time, seeing only what NHTSA had published by then.

Each week rebuilds the clusters as of that date (`build_clusters` hides later complaints),
forecasts the last WINDOW weeks of each model year of each cluster from the year before them,
and records the weeks that score as a signal. `match_recalls` then checks the signals against
the recalls NHTSA issued.
"""

from collections.abc import Callable, Iterable, Iterator
from datetime import date, timedelta
from statistics import median
from typing import Any

import numpy as np

from earlyrecall.enrich.cluster import Corpus, build_clusters
from earlyrecall.enrich.labels import component_label
from earlyrecall.signal import (
    MIN_COUNT,
    WINDOW,
    anomaly_score,
    forecast_window,
    is_signal,
    weekly_counts,
)

HISTORY = 104  # weeks before the tested week: two years, enough for the seasonal value


def run_backtest(corpus: Corpus, start: date, end: date) -> Iterator[dict[str, Any]]:
    """Every candidate from the weeks ending on start, start + 7 days, ... up to end.

    A candidate is one model year of a cluster, in a week with at least MIN_COUNT complaints in
    the last WINDOW weeks (a defect often hits a few years; in evals/group_backtest.py per-year
    series had higher lift but lower recall than whole ones: 1.30 vs 1.12, 2.4% vs 3.6%);
    `signal` says whether it fired. Non-signals are kept as the base rate `summarize` compares
    signals with. `odinos` are the complaints of the last WINDOW weeks.
    Yielded one week at a time, after that week is fully scored, so a caller that saves them as
    they come holds only whole weeks after a crash: restart at the week after the last as_of.
    """
    as_of = start
    while as_of <= end:
        week = []
        recent_from = np.datetime64(as_of - timedelta(weeks=WINDOW), "D")
        for c in build_clusters(corpus, as_of):
            recent = c["visible"] > recent_from  # all <= as_of already
            years, volumes = np.unique(c["years"][recent], return_counts=True)
            for year, volume in zip(years.tolist(), volumes.tolist(), strict=True):
                if not year or volume < MIN_COUNT:  # unknown year, or not even a candidate
                    continue
                mine = c["years"] == year
                counts = weekly_counts(c["visible"][mine], as_of, HISTORY + 1)
                # the 1-week rule (forecast_baseline) was no better than chance in
                # evals/group_backtest.py; the WINDOW-week sum beats it
                expected, upper = forecast_window(counts)
                week.append(
                    {
                        "as_of": as_of.isoformat(),
                        "make": c["make"],
                        "model": c["model"],
                        "component": c["component"],
                        "model_year": year,
                        "signal": bool(is_signal(volume, upper)),
                        "volume": volume,  # complaints in the last WINDOW weeks: what is scored
                        "expected": expected,
                        "upper": upper,
                        "score": float(anomaly_score(volume, upper)),
                        "odinos": [o for o, m in zip(c["odinos"], mine & recent, strict=True) if m],
                    }
                )
        yield from week
        as_of += timedelta(weeks=1)


MAX_LEAD = 52  # weeks: a signal earlier than this is not credited to the recall
ODI_LIST = 20  # largest ODI-influenced recalls listed one by one in the report

# The sanity set. By rule, so results can't steer it: vehicle recalls reported 2019-01-07 to
# 2025-12-28, the largest of each manufacturer, then the 4 largest per kind of defect.
KNOWN_RECALLS = {
    "20V024000": "Toyota airbag control module",
    "21V050000": "GM airbag inflator (Takata)",
    "21V158000": "Ford airbag inflator (Takata)",
    "19V501000": "Honda airbag inflator (Takata)",
    "19V645000": "GM brake power assist",
    "23V652000": "Kia brake control unit",
    "23V651000": "Hyundai brake control unit",
    "23V162000": "Ford brake hoses",
    "23V858000": "Honda fuel pump",
    "20V012000": "Toyota fuel pump",
    "25V455000": "Ford fuel pump",
    "22V955000": "Mercedes fuel pump",
}


def _pairs(
    signals: Iterable[dict[str, Any]],
    recalls: Iterable[dict[str, Any]],
    years_of: Callable[[dict[str, Any]], set[int]],
) -> Iterator[tuple[int, dict[str, Any], dict[str, Any], int]]:
    """Every (signal index, signal, recall row, lead in days) that counts as a match.

    A signal matches a recall row with the same make and model, the same canonical component,
    a model year in `years_of(signal)` (the whole cluster spans too many years), and a report
    date (`received_date`) 1 day to MAX_LEAD weeks after the signal's as_of.
    """
    by_group: dict[tuple[Any, Any, str | None], list[dict[str, Any]]] = {}
    for r in recalls:
        key = (r["make"], r["model"], component_label(r["component"]))
        by_group.setdefault(key, []).append(r)

    for i, s in enumerate(signals):
        candidates = by_group.get((s["make"], s["model"], s["component"]))
        if not candidates:
            continue
        as_of = date.fromisoformat(s["as_of"])
        years = years_of(s)
        for r in candidates:
            lead = (r["received_date"] - as_of).days
            if r["model_year"] in years and 0 < lead <= 7 * MAX_LEAD:
                yield i, s, r, lead


def match_recalls(
    signals: Iterable[dict[str, Any]],
    recalls: Iterable[dict[str, Any]],
    years_of: Callable[[dict[str, Any]], set[int]],
) -> list[dict[str, Any]]:
    """One row per recall campaign that a signal fired before (see `_pairs`): the earliest
    such signal wins. Recalls hold one row per campaign x vehicle x component, so a campaign is
    matched once.
    """
    best: dict[str, dict[str, Any]] = {}
    for _, s, r, lead in _pairs(signals, recalls, years_of):
        old = best.get(r["campaign_no"])
        if old is None or s["as_of"] < old["signal_as_of"]:
            best[r["campaign_no"]] = {
                "campaign_no": r["campaign_no"],
                "report_date": r["received_date"].isoformat(),
                "make": s["make"],
                "model": s["model"],
                "component": s["component"],
                "signal_as_of": s["as_of"],
                "lead_weeks": lead // 7,
            }
    return sorted(best.values(), key=lambda m: m["campaign_no"])


def summarize(
    signals: list[dict[str, Any]],
    recalls: list[dict[str, Any]],
    years_of: Callable[[dict[str, Any]], set[int]],
    start: date,
    end: date,
    candidates: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """(matches, report) for a backtest that stepped weekly from start to end.

    Recall is over the campaigns a signal in the window could have caught: a report date in
    (start, end + MAX_LEAD weeks] and a component we can label. A false alarm is a signal that
    precedes no recall at all (not only one that lost the earliest-signal race).
    The base fields answer "is a signal better than any busy group?": `candidates` are every
    group-week the detector could have picked (signals included), each with a `volume`; busy
    groups get more recalls, so base_precision is the hit rate of candidates of the same volume
    (log2 bins), averaged over the signals. lift = precision / base_precision: 1 is chance.
    The odi fields restrict recall to ODI-influenced campaigns, the complaint-driven ones.
    known_recalls lists the KNOWN_RECALLS that were reachable, caught or not.
    Recall rows need `influenced_by` and `potentially_affected` besides the matching fields.
    """
    last = end + timedelta(weeks=MAX_LEAD)
    # only these can match a signal dated start..end; filtering once keeps the shuffles cheap
    recalls = [
        r for r in recalls if start < r["received_date"] <= last and component_label(r["component"])
    ]
    matches = match_recalls(signals, recalls, years_of)
    hits = {i for i, *_ in _pairs(signals, recalls, years_of)}
    reachable = {r["campaign_no"] for r in recalls}
    weeks = (end - start).days // 7 + 1
    false_alarms = len(signals) - len(hits)
    leads = [m["lead_weeks"] for m in matches]

    by_no = {m["campaign_no"]: m for m in matches}
    biggest: dict[str, dict[str, Any]] = {}  # campaign -> its row with the most vehicles
    for r in recalls:
        size = r["potentially_affected"] or 0
        if size >= biggest.get(r["campaign_no"], {}).get("size", -1):
            biggest[r["campaign_no"]] = {"row": r, "size": size}
    # recalls NHTSA's defects office (ODI) pushed for, which complaints drive
    odi = {no: o for no, o in biggest.items() if o["row"]["influenced_by"] == "ODI"}
    largest = sorted(odi.values(), key=lambda o: -o["size"])[:ODI_LIST]
    odi_matched = sum(no in by_no for no in odi)

    def listed(o: dict[str, Any]) -> dict[str, Any]:
        no = o["row"]["campaign_no"]
        return {
            "campaign_no": no,
            "make": o["row"]["make"],
            "model": o["row"]["model"],
            "potentially_affected": o["size"],
            "report_date": o["row"]["received_date"].isoformat(),
            "hit": no in by_no,
            "lead_weeks": by_no.get(no, {}).get("lead_weeks"),
        }

    precision = len(hits) / len(signals) if signals else None
    base = base_precision(signals, candidates, recalls, years_of) if candidates else None

    return matches, {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "weeks": weeks,
        "signals": len(signals),
        "recalls_reachable": len(reachable),
        "recalls_matched": len(matches),
        "recall": len(matches) / len(reachable) if reachable else None,
        "median_lead_weeks": float(median(leads)) if leads else None,
        "false_alarms": false_alarms,
        "false_alarms_per_week": false_alarms / weeks,
        "hit_signals": len(hits),
        "precision": precision,
        "candidates": len(candidates) if candidates else None,
        "base_precision": base,
        "lift": precision / base if precision is not None and base else None,
        "odi_reachable": len(odi),
        "odi_matched": odi_matched,
        "odi_recall": odi_matched / len(odi) if odi else None,
        "odi_largest": [listed(o) for o in largest],
        "known_recalls": [
            {"defect": defect, **listed(biggest[no])}
            for no, defect in KNOWN_RECALLS.items()
            if no in biggest
        ],
    }


def _size_bin(record: dict[str, Any]) -> int:
    return int(np.log2(max(record["volume"], 1)))


def base_precision(
    signals: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    recalls: list[dict[str, Any]],
    years_of: Callable[[dict[str, Any]], set[int]],
) -> float | None:
    """Hit rate of candidates in each signal's volume bin, averaged over the signals.

    `recalls` already filtered to the reachable ones. None when no signal's bin has candidates.
    """
    hit = {i for i, *_ in _pairs(candidates, recalls, years_of)}
    bins: dict[int, list[int]] = {}
    for i, c in enumerate(candidates):
        bins.setdefault(_size_bin(c), []).append(i in hit)
    rates = [float(np.mean(bins[b])) for s in signals if (b := _size_bin(s)) in bins]
    return float(np.mean(rates)) if rates else None
