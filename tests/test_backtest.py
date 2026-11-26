from datetime import date

import numpy as np
import pytest

from earlyrecall.backtest import run_backtest
from earlyrecall.db import EMBED_DIM
from earlyrecall.enrich import cluster
from earlyrecall.enrich.cluster import Corpus

pytest.importorskip("scipy")


def test_burst_is_flagged_in_its_week_and_never_before(monkeypatch: pytest.MonkeyPatch) -> None:
    # one complaint every Monday of 2021, then 20 on Wed 2022-01-05
    weekly = np.datetime64("2021-01-04") + 7 * np.arange(52)
    burst = np.full(20, np.datetime64("2022-01-05"))
    visible = np.concatenate([weekly, burst]).astype("datetime64[D]")
    n = len(visible)
    corpus = Corpus(
        np.array([f"O{i:02d}" for i in range(n)], dtype=object),
        np.zeros((n, EMBED_DIM), dtype=np.float16),
        {("MAKE", "MODEL", "SERVICE BRAKES"): (np.arange(n, dtype=np.int32), visible)},
    )
    monkeypatch.setattr(cluster, "cluster_ids", lambda v: np.zeros(len(v)))  # one cluster

    signals = list(run_backtest(corpus, date(2021, 12, 6), date(2022, 1, 17)))
    assert [s["as_of"] for s in signals] == ["2022-01-10"]  # the week of Jan 4-10 holds the burst
    (s,) = signals
    assert s["actual"] == 20 and s["expected"] == 1 and len(s["odinos"]) == n
