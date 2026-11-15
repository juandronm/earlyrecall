"""As-of reads: the only way the pipeline reads complaints and recalls.

Every read takes `as_of` and returns only rows with visible_date <= as_of, the day NHTSA
published the row (see db.py). Never filter on fail_date: a complaint can describe a failure
from years earlier but only becomes visible once it is filed.
"""

from datetime import date
from typing import Any

import psycopg
from psycopg.rows import dict_row

# Column names go into the SQL text, so only these are accepted as filters.
FILTERS = frozenset({"make", "model", "model_year", "component"})


def _as_of(
    conn: psycopg.Connection, table: str, as_of: date, filters: dict[str, Any]
) -> list[dict[str, Any]]:
    unknown = filters.keys() - FILTERS
    if unknown:
        raise ValueError(f"unknown filter(s): {sorted(unknown)}")
    # None means "unknown" (e.g. NHTSA year 9999); `= NULL` would silently match nothing
    where = "".join(
        f" AND {col} IS NULL" if v is None else f" AND {col} = %({col})s"
        for col, v in filters.items()
    )
    # shortcut: returns all rows in memory; switch to a server-side cursor when a caller
    # needs a full-table scan (the backtest should aggregate in SQL instead).
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            f"SELECT * FROM {table} WHERE visible_date <= %(as_of)s{where}",
            {"as_of": as_of, **filters},
        )
        return cur.fetchall()


def complaints_as_of(conn: psycopg.Connection, as_of: date, **filters: Any) -> list[dict[str, Any]]:
    """Complaints visible on `as_of`, optionally filtered by make, model, model_year, component."""
    return _as_of(conn, "complaints", as_of, filters)


def recalls_as_of(conn: psycopg.Connection, as_of: date, **filters: Any) -> list[dict[str, Any]]:
    """Recalls visible on `as_of`, optionally filtered by make, model, model_year, component."""
    return _as_of(conn, "recalls", as_of, filters)
