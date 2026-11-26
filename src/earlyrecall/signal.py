"""Signal detection on cluster time series: weekly counts (forecast and anomaly score come next)."""

from datetime import date

import numpy as np


def weekly_counts(visible: np.ndarray, as_of: date, weeks: int) -> np.ndarray:
    """Complaints per week, oldest first; week i ends on as_of - 7*(weeks-1-i) days (inclusive).

    `visible` must be sorted (build_clusters returns it so). Dates after `as_of` and before the
    first week are not counted.
    """
    ends = np.datetime64(as_of, "D") - 7 * np.arange(weeks, -1, -1)  # weeks + 1 edges
    return np.diff(np.searchsorted(visible.astype("datetime64[D]"), ends, side="right"))
