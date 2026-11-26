"""Backtest: replay history one week at a time, seeing only what NHTSA had published by then.

Each week rebuilds the clusters as of that date (`build_clusters` hides later complaints),
forecasts each cluster's newest week from the weeks before it, and records the weeks that
score as a signal. Matching signals to recalls is a separate step.
"""

from collections.abc import Iterator
from datetime import date, timedelta
from typing import Any

from earlyrecall.enrich.cluster import Corpus, build_clusters
from earlyrecall.signal import (
    MIN_COUNT,
    anomaly_score,
    forecast_baseline,
    is_signal,
    weekly_counts,
)

HISTORY = 104  # weeks before the tested week: two years, enough for the seasonal value


def run_backtest(corpus: Corpus, start: date, end: date) -> Iterator[dict[str, Any]]:
    """Every signal from the weeks ending on start, start + 7 days, ... up to end, yielded as
    found so a caller can save them before the run ends."""
    as_of = start
    while as_of <= end:
        for c in build_clusters(corpus, as_of):
            counts = weekly_counts(c["visible"], as_of, HISTORY + 1)
            actual = int(counts[-1])  # the week ending on as_of
            if actual < MIN_COUNT:  # can't be a signal: skip the forecast
                continue
            expected, upper = forecast_baseline(counts[:-1])
            if is_signal(actual, upper):
                yield {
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
        as_of += timedelta(weeks=1)
