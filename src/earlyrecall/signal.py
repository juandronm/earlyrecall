"""Signal detection on cluster time series: weekly counts and the baseline forecast
(anomaly score comes next)."""

from datetime import date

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
