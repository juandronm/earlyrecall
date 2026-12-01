"""Why does a backtest miss the ODI-influenced recalls? One reason per campaign.

    uv run python -m evals.diagnose_backtest evals/reports/backtest_signals_<start>_<end>.jsonl

Reads the signals and matches files of a finished backtest (no re-clustering). For each
ODI-influenced campaign the window could reach, it picks the first reason that applies:

  matched          a signal caught it
  equipment        not a vehicle campaign (E/T/C: inflators, tires, child seats)
  no_label         no recall row has a component we can label
  no_complaints    no complaint of its make/model/component was visible before the report
  cluster_fired    a cluster signal of the same make/model/component fired in the lead window,
                   but its week's model years missed the recall's
  group_fires      no cluster fired, but the whole make/model/component group passes is_signal
                   in some week of the lead window (cluster instability / dilution)
  quiet            complaints exist, but no week passes even at group level

The group series come from the complaints table (canonical label of the complaint's own
component), not from the embedded corpus, so they can hold a few more complaints than clusters.
"""

import argparse
import json
from collections import Counter
from collections.abc import Iterable
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from earlyrecall.backtest import HISTORY, MAX_LEAD
from earlyrecall.enrich.labels import component_label
from earlyrecall.signal import WINDOW, anomaly_score, forecast_window, is_signal, weekly_counts

REASONS = (
    "matched",
    "equipment",
    "no_label",
    "no_complaints",
    "cluster_fired",
    "group_fires",
    "quiet",
)

Group = tuple[str, str, str]


def group_scan(
    visible: np.ndarray, years: np.ndarray, report: date, weeks: list[date], keep: set[int] | None
) -> dict[str, Any]:
    """Group-level detector over the backtest weeks in the recall's lead window.

    `visible` sorted, `years` aligned with it; `keep` limits to those model years (None = all).
    """
    if keep is not None:
        visible = visible[np.isin(years, list(keep))]
    lead = [w for w in weeks if 0 < (report - w).days <= 7 * MAX_LEAD]
    best, fired = float("-inf"), None
    for w in lead:
        counts = weekly_counts(visible, w, HISTORY + 1)
        actual = int(counts[-WINDOW:].sum())  # the backtest's rule: the last WINDOW weeks
        _, upper = forecast_window(counts)
        best = max(best, float(anomaly_score(actual, upper)))
        if fired is None and is_signal(actual, upper):
            fired = w.isoformat()
    before = np.datetime64(report, "D")
    year_ago = before - np.timedelta64(7 * MAX_LEAD, "D")
    return {
        "complaints_52wk": int(((visible > year_ago) & (visible <= before)).sum()),
        "max_score": None if best == float("-inf") else round(best, 2),
        "first_signal": fired,
    }


def diagnose(
    recalls: Iterable[dict[str, Any]],
    groups: dict[Group, tuple[np.ndarray, np.ndarray]],
    signals: list[dict[str, Any]],
    matched: set[str],
    start: date,
    end: date,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """(one row per ODI campaign, report). `groups`: (make, model, label) -> (sorted visible
    dates, model years). Reachable as in `summarize`: report date in (start, end + MAX_LEAD]."""
    last = end + timedelta(weeks=MAX_LEAD)
    weeks = [start + timedelta(weeks=k) for k in range((end - start).days // 7 + 1)]
    reachable = [r for r in recalls if start < r["received_date"] <= last]

    campaigns: dict[str, list[dict[str, Any]]] = {}
    for r in reachable:
        campaigns.setdefault(r["campaign_no"], []).append(r)

    # the whole denominator, not only ODI: how much of it can never match
    denom: Counter[str] = Counter()
    for no, rows in campaigns.items():
        if no[2:3] != "V":
            denom["equipment"] += 1
        elif not any(component_label(r["component"]) for r in rows):
            denom["no_label"] += 1
        else:
            denom["vehicle_labeled"] += 1

    fired_at: dict[Group, list[date]] = {}
    for s in signals:
        fired_at.setdefault((s["make"], s["model"], s["component"]), []).append(
            date.fromisoformat(s["as_of"])
        )

    out = []
    for no, rows in sorted(campaigns.items()):
        if not any(r["influenced_by"] == "ODI" for r in rows):
            continue
        report = rows[0]["received_date"]
        years_by: dict[Group, set[int]] = {}
        for r in rows:
            label = component_label(r["component"])
            if label:
                years_by.setdefault((r["make"], r["model"], label), set()).add(r["model_year"])
        before = np.datetime64(report, "D")
        seen = {k for k in years_by if k in groups and (groups[k][0] < before).any()}
        scans = {
            k: {
                "all_years": group_scan(*groups[k], report, weeks, None),
                "recall_years": group_scan(*groups[k], report, weeks, years_by[k]),
            }
            for k in seen
        }
        cluster_fired = any(
            0 < (report - w).days <= 7 * MAX_LEAD for k in seen for w in fired_at.get(k, [])
        )
        if no in matched:
            reason = "matched"
        elif no[2:3] != "V":
            reason = "equipment"
        elif not years_by:
            reason = "no_label"
        elif not seen:
            reason = "no_complaints"
        elif cluster_fired:
            reason = "cluster_fired"
        elif any(s["all_years"]["first_signal"] for s in scans.values()):
            reason = "group_fires"
        else:
            reason = "quiet"
        out.append(
            {
                "campaign_no": no,
                "reason": reason,
                "report_date": report.isoformat(),
                "potentially_affected": max((r["potentially_affected"] or 0) for r in rows),
                "groups": [
                    {"make": k[0], "model": k[1], "component": k[2], **v}
                    for k, v in sorted(scans.items())
                ],
            }
        )

    reasons = Counter(o["reason"] for o in out)
    return out, {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "reachable": len(campaigns),
        "reachable_breakdown": dict(denom),
        "odi_campaigns": len(out),
        "odi_reasons": {k: reasons.get(k, 0) for k in REASONS},
        # would the group-level detector, filtered to the recall's model years, have fired?
        "odi_group_fires_recall_years": sum(
            any(g["recall_years"]["first_signal"] for g in o["groups"]) for o in out
        ),
    }


def load_groups(
    conn: Any, keys: set[tuple[str, str]]
) -> dict[Group, tuple[np.ndarray, np.ndarray]]:
    """(make, model, label) -> (sorted visible dates, model years) for the given make/models."""
    rows = conn.execute(
        """SELECT make, model, component, odino, min(model_year), min(visible_date)
           FROM complaints
           WHERE (make, model) IN (SELECT * FROM unnest(%s::text[], %s::text[]))
           GROUP BY 1, 2, 3, 4""",
        ([k[0] for k in keys], [k[1] for k in keys]),
    ).fetchall()
    per: dict[Group, dict[str, tuple[int, date]]] = {}
    for make, model, comp, odino, year, visible in rows:
        label = component_label(comp)
        if label:  # one complaint counts once per group, at its first visible date
            old = per.setdefault((make, model, label), {}).get(odino)
            if old is None or visible < old[1]:
                per[(make, model, label)][odino] = (year or 0, visible)
    groups = {}
    for key, members in per.items():
        pairs = sorted(members.values(), key=lambda p: p[1])
        groups[key] = (
            np.array([d for _, d in pairs], dtype="datetime64[D]"),
            np.array([y for y, _ in pairs], dtype=np.int32),
        )
    return groups


def main() -> None:
    import psycopg
    from psycopg.rows import dict_row

    from earlyrecall.config import Settings

    parser = argparse.ArgumentParser()
    parser.add_argument("signals", type=Path, help="backtest_signals_<start>_<end>.jsonl")
    args = parser.parse_args()
    _, first, last = args.signals.stem.rsplit("_", 2)
    start, end = date.fromisoformat(first), date.fromisoformat(last)
    records = (json.loads(line) for line in args.signals.open())
    signals = [r for r in records if r.get("signal", True)]  # candidates are not signals
    matches_path = args.signals.with_name(args.signals.name.replace("signals", "matches", 1))
    matched = {json.loads(line)["campaign_no"] for line in matches_path.open()}

    with psycopg.connect(Settings().database_url.replace("+psycopg", "", 1)) as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                "SELECT campaign_no, make, model, model_year, component, received_date,"
                " influenced_by, potentially_affected FROM recalls"
                " WHERE received_date > %s AND received_date <= %s",
                (start, end + timedelta(weeks=MAX_LEAD)),
            )
            recalls = cur.fetchall()
        odi = {r["campaign_no"] for r in recalls if r["influenced_by"] == "ODI"}
        keys = {(r["make"], r["model"]) for r in recalls if r["campaign_no"] in odi}
        groups = load_groups(conn, keys)

    rows, report = diagnose(recalls, groups, signals, matched, start, end)
    out = Path("evals/reports") / f"diagnose_{start}_{end}.json"
    out.write_text(json.dumps({**report, "campaigns": rows}, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
