from datetime import date

import numpy as np
import pytest

from evals import group_backtest
from evals.group_backtest import evaluate, scan, split_years

pytest.importorskip("scipy")

KEY = ("MAKE", "MODEL", "SERVICE BRAKES")
AS_OF = date(2022, 1, 9)


def _days(per_week: list[int], last: str = "2022-01-09") -> np.ndarray:
    """`per_week[i]` complaints on the last day of week i, the final week ending on `last`."""
    ends = np.datetime64(last, "D") - 7 * np.arange(len(per_week) - 1, -1, -1)
    return np.repeat(ends, per_week)


def test_defect_in_one_model_year_fires_only_on_its_own_series() -> None:
    rng = np.random.default_rng(0)
    steady = _days(rng.poisson(60, 113).tolist())  # model year 2018: a busy, steady group
    ramp = _days([1] * 105 + [2, 3, 4, 5, 6, 7, 8, 9])  # model year 2020: 1 a week, then grows
    visible = np.concatenate([steady, ramp])
    years = np.concatenate([np.full(len(steady), 2018), np.full(len(ramp), 2020)])
    order = np.argsort(visible, kind="stable")
    series = [(KEY, visible[order], years[order])]

    (group,) = scan(series, "window", AS_OF, AS_OF)
    assert not group["signal"]  # +40 on ~480 in 8 weeks is noise for the whole group

    by_year = {tuple(c["years"]): c for c in scan(split_years(series), "window_year", AS_OF, AS_OF)}
    assert by_year[(2020,)]["signal"] and not by_year[(2018,)]["signal"]
    assert by_year[(2020,)]["volume"] == 44


def test_forecast_sees_only_the_weeks_before_the_window() -> None:
    series = [(KEY, _days([1] * 100 + [50] * 8), np.full(500, 2020))]  # 50s are the scored window
    seen: list[np.ndarray] = []

    def forecast(contexts: list[np.ndarray]) -> list[float]:
        seen.extend(contexts)
        return [1000.0] * len(contexts)

    (high,) = scan(series, "chronos", AS_OF, AS_OF, forecast)
    assert len(seen) == 1 and seen[0].max() == 1 and len(seen[0]) == 97
    assert not high["signal"]  # 400 complaints are under the forecast's 1000
    (own,) = scan(series, "window", AS_OF, AS_OF)
    assert own["signal"]


def test_chronos_rules_use_the_forecast_and_split_by_year(monkeypatch: pytest.MonkeyPatch) -> None:
    high = [1000.0]  # so high that nothing can fire
    monkeypatch.setattr(group_backtest, "load_chronos", lambda: lambda ctx: high * len(ctx))
    days = _days([1] * 100 + [20] * 8)
    years = np.where(np.arange(len(days)) % 2, 2019, 2020)  # two busy model years
    recall = {
        "campaign_no": "22V000001",
        "make": "MAKE",
        "model": "MODEL",
        "model_year": 2020,
        "component": "SERVICE BRAKES",
        "received_date": date(2022, 3, 1),
        "influenced_by": None,
        "potentially_affected": 1,
    }
    rules = ("window", "chronos", "window_year", "chronos_year")
    out = evaluate({KEY: (days, years)}, [recall], AS_OF, AS_OF, rules)

    assert {r: out[r]["candidates"] for r in rules} == {
        "window": 1,
        "chronos": 1,
        "window_year": 2,
        "chronos_year": 2,
    }
    assert out["window"]["signals"] == 1 and out["window_year"]["signals"] == 2
    assert out["chronos"]["signals"] == out["chronos_year"]["signals"] == 0


def test_unaligned_end_never_counts_days_after_as_of() -> None:
    # 5 complaints on Jan 9 (as_of) and 50 on Jan 10: the scan ends 6 days past the last week
    visible = np.concatenate([_days([5]), np.full(50, np.datetime64("2022-01-10"))])
    series = [(KEY, visible, np.full(len(visible), 2020))]
    (only,) = scan(series, "window", AS_OF, date(2022, 1, 15))
    assert only["as_of"] == "2022-01-09" and only["volume"] == 5
