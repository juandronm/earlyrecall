from datetime import date, timedelta

import psycopg
import pytest

from earlyrecall.asof import complaints_as_of, recalls_as_of
from earlyrecall.ingest.nhtsa import load_complaints, load_recalls
from tests.test_nhtsa import line, rcl_line

AS_OF = date(2022, 1, 10)


def ids(rows: list[dict[str, object]], key: str, prefix: str) -> set[object]:
    """Only the test rows: once the real backfill is loaded, the table holds more."""
    return {r[key] for r in rows if str(r[key]).startswith(prefix)}


@pytest.mark.db
def test_complaints_as_of_never_leaks_rows_published_later(pg: psycopg.Connection) -> None:
    load_complaints(
        pg,
        [
            line("T1", received="20220103", added="20220105"),  # visible 01-05
            line("T2", received="20220103", added="20220110"),  # visible on as_of itself
            line("T3", received="20220103", added="20220111"),  # filed before, published after
            line("T4", received="20220111", added="20220105"),  # added before received (NHTSA)
        ],
    )
    # one model year keeps every read small on the 2M+ backfilled rows
    escape = {"make": "FORD", "model": "ESCAPE", "model_year": 2021}
    assert ids(complaints_as_of(pg, AS_OF, **escape), "cmplid", "T") == {"T1", "T2"}
    # sweep over the real rows of that model too
    for days in range(-3, 4):
        as_of = AS_OF + timedelta(days=days)
        assert all(r["visible_date"] <= as_of for r in complaints_as_of(pg, as_of, **escape))


@pytest.mark.db
def test_recalls_as_of_uses_publish_date(pg: psycopg.Connection) -> None:
    load_recalls(
        pg,
        [
            rcl_line("900001", received="20220301", added="20220310"),  # visible 03-10
            rcl_line("900002", received="20220301", added=""),  # no added date: received
        ],
    )
    escape = {"make": "FORD", "model": "ESCAPE", "model_year": 2021}
    assert ids(recalls_as_of(pg, date(2022, 3, 5), **escape), "record_id", "9000") == {900002}
    both = {900001, 900002}
    assert ids(recalls_as_of(pg, date(2022, 3, 10), **escape), "record_id", "9000") == both


@pytest.mark.db
def test_filters_narrow_and_unknown_filters_are_refused(pg: psycopg.Connection) -> None:
    load_complaints(pg, [line("T1"), line("T2", year="2019"), line("T3", year="9999")])
    rows = complaints_as_of(pg, AS_OF, make="FORD", model="ESCAPE", model_year=2019)
    assert ids(rows, "cmplid", "T") == {"T2"}
    # unknown model year is stored as NULL and must still be findable
    rows = complaints_as_of(pg, AS_OF, make="FORD", model="ESCAPE", model_year=None)
    assert ids(rows, "cmplid", "T") == {"T3"}
    with pytest.raises(ValueError, match="unknown filter"):
        complaints_as_of(pg, AS_OF, **{"1=1; DROP TABLE complaints; --": 1})
