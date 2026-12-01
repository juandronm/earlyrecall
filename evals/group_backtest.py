"""Compare signal rules on whole make/model/component groups, without clustering.

    uv run python -m evals.group_backtest 2019-01-06 2024-12-29

Minutes instead of hours, so detectors can be tried here before the cluster backtest. Every
group-week with at least MIN_COUNT complaints in the last WINDOW weeks is a candidate; each
rule picks its signals among them and is scored with `backtest.summarize`, whose lift compares
it with candidates of the same volume (1 = no better than picking busy groups).

Rules:
  week         one week against the seasonal-naive Poisson bound (what the backtest used first)
  window       the last WINDOW weeks summed, against a negative binomial of the year before
  window_year  `window` on each model year's own series (a defect often hits a few years)
"""

import argparse
import json
from collections.abc import Iterable
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from earlyrecall.backtest import HISTORY, MAX_LEAD, summarize
from earlyrecall.signal import (
    MIN_COUNT,
    WINDOW,
    anomaly_score,
    forecast_baseline,
    forecast_window,
    is_signal,
    weekly_counts,
)

RULES = ("week", "window", "window_year")
Series = tuple[tuple[str, str, str], np.ndarray, np.ndarray]  # key, sorted dates, model years


def scan(series: Iterable[Series], rule: str, start: date, end: date) -> list[dict[str, Any]]:
    """Every candidate group-week from start to end, with `signal` set by `rule`."""
    n_weeks = (end - start).days // 7 + 1
    span = HISTORY + 1
    out = []
    for (make, model, comp), visible, years in series:
        # one pass per series: week k of the scan is the slice ending at index k + span. Count
        # up to the last scanned week, not `end`: an unaligned end would leak future days
        last = start + timedelta(weeks=n_weeks - 1)
        allc = weekly_counts(visible, last, n_weeks + span - 1)
        for k in range(n_weeks):
            counts = allc[k : k + span]
            volume = int(counts[-WINDOW:].sum())
            if volume < MIN_COUNT:
                continue
            as_of = start + timedelta(weeks=k)
            if rule == "week":
                actual = int(counts[-1])
                _, upper = forecast_baseline(counts[:-1]) if actual >= MIN_COUNT else (0, 0)
            else:
                actual = volume
                _, upper = forecast_window(counts)
            hi = np.datetime64(as_of, "D")
            recent = (visible > hi - np.timedelta64(7 * WINDOW, "D")) & (visible <= hi)
            out.append(
                {
                    "as_of": as_of.isoformat(),
                    "make": make,
                    "model": model,
                    "component": comp,
                    "volume": volume,
                    "signal": bool(is_signal(actual, upper)),
                    "score": float(anomaly_score(actual, upper)),
                    "years": sorted(set(years[recent].tolist())),
                }
            )
    return out


def split_years(series: Iterable[Series]) -> Iterable[Series]:
    """One series per model year of each group (unknown year 0 dropped)."""
    for key, visible, years in series:
        for y in np.unique(years):
            if y:
                yield key, visible[years == y], years[years == y]


def evaluate(
    groups: dict[Any, tuple[np.ndarray, np.ndarray]],
    recalls: list[dict[str, Any]],
    start: date,
    end: date,
    rules: Iterable[str] = RULES,
) -> dict[str, dict[str, Any]]:
    series = [(k, v, y) for k, (v, y) in groups.items()]
    out = {}
    for rule in rules:
        cands = scan(split_years(series) if rule == "window_year" else series, rule, start, end)
        signals = [c for c in cands if c["signal"]]
        _, report = summarize(signals, recalls, _years, start, end, cands)
        report.pop("odi_largest")
        out[rule] = report
    return out


def _years(r: dict[str, Any]) -> set[int]:
    return set(r["years"])


def main() -> None:
    import psycopg
    from psycopg.rows import dict_row

    from earlyrecall.config import Settings
    from evals.diagnose_backtest import load_groups

    parser = argparse.ArgumentParser()
    parser.add_argument("start", type=date.fromisoformat)
    parser.add_argument("end", type=date.fromisoformat)
    parser.add_argument("--rules", default=",".join(RULES))
    args = parser.parse_args()

    with psycopg.connect(Settings().database_url.replace("+psycopg", "", 1)) as conn:
        keys = set(
            conn.execute(
                "SELECT DISTINCT make, model FROM complaints"
                " WHERE visible_date > %s AND visible_date <= %s",
                (args.start - timedelta(weeks=HISTORY + 1), args.end),
            ).fetchall()
        )
        groups = load_groups(conn, keys)
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                "SELECT campaign_no, make, model, model_year, component, received_date,"
                " influenced_by, potentially_affected FROM recalls"
                " WHERE received_date > %s AND received_date <= %s",
                (args.start, args.end + timedelta(weeks=MAX_LEAD)),
            )
            recalls = cur.fetchall()

    report = evaluate(groups, recalls, args.start, args.end, args.rules.split(","))
    out = Path("evals/reports") / f"group_backtest_{args.start}_{args.end}.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    keys_shown = ("signals", "precision", "base_precision", "lift", "recall", "odi_recall")
    for rule, r in report.items():
        print(rule, {k: r[k] for k in keys_shown})
    print(f"-> {out}")


if __name__ == "__main__":
    main()
