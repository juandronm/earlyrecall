"""The loop every enrichment step shares: fill one complaint_enrichment column where it is NULL.

Only complaints still missing that column are processed, so a daily run handles just the new
ones and an interrupted backfill resumes where it stopped (each chunk commits on its own).
"""

import time
from collections.abc import Callable, Sequence
from typing import Any

import psycopg
from psycopg import sql

# Walks the odino index, so each chunk reads only its own rows (no full scan + sort per chunk).
NEXT_IDS = "SELECT DISTINCT odino FROM complaints WHERE odino > %s ORDER BY odino LIMIT %s"
# Old complaints (~13k) have one row per failure, each with its own text: use all of them.
PENDING = """
    SELECT c.odino, string_agg(DISTINCT c.description, ' ')
    FROM complaints c LEFT JOIN complaint_enrichment e USING (odino)
    WHERE c.odino = ANY(%s) AND e.{column} IS NULL AND btrim(c.description) <> ''
    GROUP BY c.odino
    ORDER BY c.odino"""

# (odino, text) rows of one chunk -> one parameter tuple per row for `upsert`
Work = Callable[[list[tuple[str, str]]], Sequence[Sequence[Any]]]


def process_pending(
    conn: psycopg.Connection,
    column: str,
    upsert: str,
    work: Work,
    limit: int | None = None,
    chunk: int = 4096,
    start_after: str = "",
) -> int:
    """Run `work` on complaints whose `column` is NULL, in odino order. Returns how many were done.

    Each chunk runs in its own `conn.transaction()`: a savepoint if a transaction is already
    open (the test fixture opens one, then rolls everything back), a commit otherwise.
    """
    pending = sql.SQL(PENDING).format(column=sql.Identifier(column))
    done, last, t0 = 0, start_after, time.perf_counter()
    while limit is None or done < limit:
        n = chunk if limit is None else min(chunk, limit - done)
        ids = [odino for (odino,) in conn.execute(NEXT_IDS, (last, n))]
        if not ids:
            break
        last = ids[-1]
        rows = conn.execute(pending, (ids,)).fetchall()  # already done or no text: skipped
        if not rows:
            continue
        params = work(rows)
        with conn.transaction(), conn.cursor() as cur:
            cur.executemany(upsert, params)
        done += len(rows)
        rate = done / (time.perf_counter() - t0)
        print(f"{column}: {done:,} complaints (avg {rate:.0f}/s), last odino {last}")
    return done
