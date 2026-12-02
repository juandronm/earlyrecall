"""Signal detection on cluster time series: weekly counts, the baseline forecast and the
anomaly score."""

from datetime import date
from typing import Any

import numpy as np


def weekly_counts(visible: np.ndarray, as_of: date, weeks: int) -> np.ndarray:
    """Complaints per week, oldest first; week i ends on as_of - 7*(weeks-1-i) days (inclusive).

    `visible` must be sorted (build_clusters returns it so). Dates after `as_of` and before the
    first week are not counted.
    """
    ends = np.datetime64(as_of, "D") - 7 * np.arange(weeks, -1, -1)  # weeks + 1 edges
    return np.diff(np.searchsorted(visible.astype("datetime64[D]"), ends, side="right"))


SEASON = 52  # weeks in a year
RECENT = 8  # weeks averaged when there is no year of history
UPPER_Q = 0.95


def forecast_baseline(counts: np.ndarray) -> tuple[float, float]:
    """Seasonal-naive forecast of the week after `counts` (oldest first): (expected, upper).

    Expected is the mean of the 5 weeks around that week one year earlier, or of the last RECENT
    weeks when the cluster is younger than a year (weeks before its first complaint don't count).
    Upper is the UPPER_Q quantile of a Poisson around it.
    """
    from scipy.stats import poisson  # ships with scikit-learn (ml extra)

    counts = np.trim_zeros(counts, "f")  # weekly_counts pads weeks before the cluster existed
    if len(counts) >= SEASON:
        expected = float(np.mean(counts[-SEASON - 2 : -SEASON + 3]))  # one week alone is noisy
    else:
        expected = float(np.mean(counts[-RECENT:])) if len(counts) else 0.0
    return expected, float(poisson.ppf(UPPER_Q, expected)) if expected > 0 else 0.0


WINDOW = 8  # weeks summed by forecast_window: pre-recall complaints build up over months


def forecast_window(counts: np.ndarray, expected: float | None = None) -> tuple[float, float]:
    """Forecast of the sum of the last WINDOW weeks of `counts` (oldest first): (expected, upper).

    Expected is WINDOW times the mean week of the SEASON weeks before the window (fewer when the
    series is younger; weeks before its first complaint don't count), unless another forecaster
    passes its own `expected`. Complaints are
    overdispersed (variance > mean), so upper is the UPPER_Q quantile of a negative binomial
    with the weekly variance/mean ratio of that history, or of a Poisson when the ratio is <= 1.
    shortcut: no seasonality (a year's mean).
    """
    from scipy.stats import nbinom, poisson

    history = np.trim_zeros(counts[:-WINDOW], "f")[-SEASON:]
    if len(history) == 0 or history.sum() == 0:
        return 0.0, 0.0
    mean = float(history.mean())
    if expected is None or expected <= 0:  # a forecaster can return <= 0: any count would fire
        expected = WINDOW * mean
    ratio = float(history.var(ddof=1)) / mean if len(history) > 1 else 1.0
    if ratio <= 1:
        return expected, float(poisson.ppf(UPPER_Q, expected))
    n = expected / (ratio - 1)  # NB with mean `expected` and variance ratio * expected
    return expected, float(nbinom.ppf(UPPER_Q, n, n / (n + expected)))


MIN_COUNT = 5  # fewest complaints in a week that can be a signal: 2 -> 4 is noise
THRESHOLD = 2.0  # anomaly score above which a week is a signal


def anomaly_score(actual: Any, upper: Any) -> Any:
    """How far `actual` is above the forecast's upper bound, in Poisson noise units.

    Noise grows with the square root of the count, so the same excess means more for a small
    cluster than for a big one. Negative when `actual` is under the bound. Takes numbers or
    arrays, so the backtest can score every cluster of a week at once.
    """
    return (actual - upper) / np.sqrt(upper + 1)


def is_signal(actual: Any, upper: Any) -> Any:
    """A week is a signal when it has at least MIN_COUNT complaints and scores above THRESHOLD.

    Numbers or arrays, like anomaly_score.
    """
    return (actual >= MIN_COUNT) & (anomaly_score(actual, upper) > THRESHOLD)
