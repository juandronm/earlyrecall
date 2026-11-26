from datetime import date

import numpy as np

from earlyrecall.signal import weekly_counts


def test_weekly_counts_bins_by_week_ending_on_as_of() -> None:
    days = [
        "2022-01-01",  # before the 3-week window: dropped
        "2022-01-02",  # last day of the week before the window: dropped
        "2022-01-03",  # first day of week 0
        "2022-01-09",  # last day of week 0
        "2022-01-10",  # week 1
        "2022-01-23",  # as_of itself: week 2
        "2022-01-24",  # after as_of: never counted
    ]
    visible = np.array(days, dtype="datetime64[D]")
    assert weekly_counts(visible, date(2022, 1, 23), 3).tolist() == [2, 1, 1]


def test_weekly_counts_empty() -> None:
    empty = np.array([], dtype="datetime64[D]")
    assert weekly_counts(empty, date(2022, 1, 23), 4).tolist() == [0, 0, 0, 0]
