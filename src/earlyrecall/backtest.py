"""Backtest: replay history one week at a time, seeing only what NHTSA had published by then.

Each week rebuilds the clusters as of that date (`build_clusters` hides later complaints),
forecasts each cluster's newest week from the weeks before it, and records the weeks that
score as a signal. `match_recalls` then checks the signals against the recalls NHTSA issued.
"""

from collections.abc import Callable, Iterable, Iterator
from datetime import date, timedelta
from statistics import median
from typing import Any

from earlyrecall.enrich.cluster import Corpus, build_clusters
from earlyrecall.enrich.labels import component_label
from earlyrecall.signal import (
    MIN_COUNT,
    anomaly_score,
    forecast_baseline,
    is_signal,
    weekly_counts,
)

HISTORY = 104  # weeks before the tested week: two years, enough for the seasonal value


def run_backtest(corpus: Corpus, start: date, end: date) -> Iterator[dict[str, Any]]:
    """Every signal from the weeks ending on start, start + 7 days, ... up to end.

    Yielded one week at a time, after that week is fully scored, so a caller that saves them as
    they come holds only whole weeks after a crash: restart at the week after the last as_of.
    """
    as_of = start
    while as_of <= end:
        week = []
        for c in build_clusters(corpus, as_of):
            counts = weekly_counts(c["visible"], as_of, HISTORY + 1)
            actual = int(counts[-1])  # the week ending on as_of
            if actual < MIN_COUNT:  # can't be a signal: skip the forecast
                continue
            expected, upper = forecast_baseline(counts[:-1])
            if is_signal(actual, upper):
                week.append(
                    {
                        "as_of": as_of.isoformat(),
                        "make": c["make"],
                        "model": c["model"],
                        "component": c["component"],
                        "actual": actual,
                        "expected": expected,
                        "upper": upper,
                        "score": float(anomaly_score(actual, upper)),
                        "odinos": c["odinos"],  # for matching recalls by model year later
                    }
                )
        yield from week
        as_of += timedelta(weeks=1)


MAX_LEAD = 52  # weeks: a signal earlier than this is not credited to the recall


def _pairs(
    signals: Iterable[dict[str, Any]],
    recalls: Iterable[dict[str, Any]],
    years_of: Callable[[dict[str, Any]], set[int]],
) -> Iterator[tuple[int, dict[str, Any], dict[str, Any], int]]:
    """Every (signal index, signal, recall row, lead in days) that counts as a match.

    A signal matches a recall row with the same make and model, the same canonical component,
    a model year among the complaints of the signal's own week (`years_of(signal)`; the whole
    cluster spans too many years), and a report date (`received_date`) 1 day to MAX_LEAD weeks
    after the signal's as_of.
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
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """(matches, report) for a backtest that stepped weekly from start to end.

    Recall is over the campaigns a signal in the window could have caught: a report date in
    (start, end + MAX_LEAD weeks] and a component we can label. A false alarm is a signal that
    precedes no recall at all (not only one that lost the earliest-signal race).
    """
    matches = match_recalls(signals, recalls, years_of)
    hits = {i for i, *_ in _pairs(signals, recalls, years_of)}
    last = end + timedelta(weeks=MAX_LEAD)
    reachable = {
        r["campaign_no"]
        for r in recalls
        if start < r["received_date"] <= last and component_label(r["component"])
    }
    weeks = (end - start).days // 7 + 1
    false_alarms = len(signals) - len(hits)
    leads = [m["lead_weeks"] for m in matches]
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
    }
