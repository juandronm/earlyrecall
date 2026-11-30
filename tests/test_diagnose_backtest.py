from datetime import date

import numpy as np
import pytest

from evals.diagnose_backtest import diagnose

pytest.importorskip("scipy")

BRAKES = "SERVICE BRAKES, HYDRAULIC:ANTILOCK"


def _recall(no: str, model: str, component: str = BRAKES) -> dict[str, object]:
    return {
        "campaign_no": no,
        "make": "MAKE",
        "model": model,
        "model_year": 2020,
        "component": component,
        "received_date": date(2019, 6, 1),
        "influenced_by": "ODI",
        "potentially_affected": 100,
    }


def test_each_odi_campaign_gets_one_reason() -> None:
    weekly = np.datetime64("2018-01-01") + 7 * np.arange(52)  # one a week through 2018
    burst = np.full(20, np.datetime64("2019-01-09"))  # then 20 in the week ending 2019-01-13
    loud = np.concatenate([weekly, burst]).astype("datetime64[D]")
    groups = {
        ("MAKE", "LOUD", "SERVICE BRAKES"): (loud, np.full(len(loud), 2020)),
        ("MAKE", "QUIET", "SERVICE BRAKES"): (weekly.astype("datetime64[D]"), np.full(52, 2020)),
        ("MAKE", "FIRED", "SERVICE BRAKES"): (loud, np.full(len(loud), 2019)),
    }
    fired = {"as_of": "2019-01-13", "make": "MAKE", "model": "FIRED", "component": "SERVICE BRAKES"}
    recalls = [
        _recall("19V001000", "LOUD"),
        _recall("19V002000", "QUIET"),
        _recall("19V003000", "FIRED"),
        _recall("19V004000", "NONE"),
        _recall("19V005000", "LOUD", component="UNKNOWN OR OTHER"),
        _recall("19E006000", "LOUD"),
        _recall("19V007000", "LOUD"),
    ]
    rows, report = diagnose(
        recalls, groups, [fired], {"19V007000"}, date(2019, 1, 6), date(2019, 3, 31)
    )
    assert {r["campaign_no"]: r["reason"] for r in rows} == {
        "19V001000": "group_fires",
        "19V002000": "quiet",
        "19V003000": "cluster_fired",
        "19V004000": "no_complaints",
        "19V005000": "no_label",
        "19E006000": "equipment",
        "19V007000": "matched",
    }
    assert sum(report["odi_reasons"].values()) == report["odi_campaigns"] == 7
    assert report["reachable_breakdown"] == {"equipment": 1, "no_label": 1, "vehicle_labeled": 5}
    # the three LOUD campaigns fire on recall years too; FIRED's complaints are 2019 models
    assert report["odi_group_fires_recall_years"] == 3
