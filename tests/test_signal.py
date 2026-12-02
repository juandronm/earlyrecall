from datetime import date

import numpy as np
import pytest

from earlyrecall.signal import (
    WINDOW,
    anomaly_score,
    forecast_baseline,
    forecast_window,
    is_signal,
    weekly_counts,
)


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


def test_baseline_uses_same_week_last_year() -> None:
    pytest.importorskip("scipy")
    counts = np.full(60, 3)
    counts[-54:-49] = 10  # the 5 weeks around the forecast week, a year earlier
    expected, upper = forecast_baseline(counts)
    assert expected == 10 and upper > expected


def test_baseline_short_history_uses_recent_mean_and_flags_a_jump() -> None:
    pytest.importorskip("scipy")
    counts = np.array([100, 4, 4, 4, 4, 4, 4, 4, 4])  # the old spike is outside the last 8 weeks
    expected, upper = forecast_baseline(counts)
    assert expected == 4
    assert 4 <= upper < 20  # a flat week stays under the bound, a jump to 20 goes over it


def test_baseline_empty_or_all_zero() -> None:
    pytest.importorskip("scipy")
    assert forecast_baseline(np.array([], dtype=int)) == (0.0, 0.0)
    assert forecast_baseline(np.zeros(10, dtype=int)) == (0.0, 0.0)


def test_baseline_ignores_weeks_before_the_cluster_existed() -> None:
    pytest.importorskip("scipy")
    counts = np.concatenate([np.zeros(91, dtype=int), np.full(13, 4)])  # 3-month-old cluster
    assert forecast_baseline(counts)[0] == 4


def test_signal_needs_enough_complaints_above_the_bound() -> None:
    assert not is_signal(4, 5)  # expected 2, upper 5: under the bound
    assert not is_signal(1, 0)  # a quiet cluster gets one complaint: under MIN_COUNT
    assert anomaly_score(20, 8) == 4.0 and is_signal(20, 8)  # expected 4 jumps to 20
    assert is_signal(5, 0) and not is_signal(4, 0)  # upper 0: only the count of 5 decides


def test_signal_scores_many_clusters_at_once() -> None:
    actual, upper = np.array([4, 1, 20, 5]), np.array([5.0, 0.0, 8.0, 0.0])
    assert is_signal(actual, upper).tolist() == [False, False, True, True]


def test_big_steady_cluster_noise_is_not_a_signal() -> None:
    pytest.importorskip("scipy")
    _, upper = forecast_baseline(np.full(10, 100))
    assert not is_signal(125, upper)  # a normal ups-and-downs week for a cluster of ~100/week
    assert is_signal(200, upper)


def _window_fires(counts: np.ndarray) -> bool:
    _, upper = forecast_window(counts)
    return bool(is_signal(int(counts[-WINDOW:].sum()), upper))


def test_window_flat_series_does_not_fire() -> None:
    pytest.importorskip("scipy")
    rng = np.random.default_rng(0)
    assert not _window_fires(rng.poisson(10, 105))


def test_window_slow_ramp_fires() -> None:
    pytest.importorskip("scipy")
    rng = np.random.default_rng(0)
    ramp = np.linspace(10, 30, WINDOW).round().astype(int)  # 10 -> 30 a week over 8 weeks
    assert _window_fires(np.concatenate([rng.poisson(10, 97), ramp]))


def test_window_one_week_outlier_on_a_big_group_does_not_fire() -> None:
    pytest.importorskip("scipy")
    rng = np.random.default_rng(0)
    counts = rng.poisson(100, 105)
    counts[-1] = 160  # a 6-sigma week for one week, but 8 weeks sum to only ~+7%
    assert not _window_fires(counts)
    assert is_signal(160, forecast_baseline(counts[:-1])[1])  # the 1-week rule would fire


def test_window_non_positive_forecast_falls_back_to_the_mean() -> None:
    counts = np.full(105, 2)
    assert forecast_window(counts, -0.1) == forecast_window(counts, 0.0) == forecast_window(counts)
    assert forecast_window(counts, 40.0)[0] == 40.0


def test_window_new_group_has_no_baseline() -> None:
    pytest.importorskip("scipy")
    counts = np.concatenate([np.zeros(97, dtype=int), np.full(WINDOW, 2)])
    assert forecast_window(counts) == (0.0, 0.0)  # MIN_COUNT alone decides
