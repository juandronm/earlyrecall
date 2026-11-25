from collections.abc import Iterator

import psycopg
import pytest

from earlyrecall.config import Settings


@pytest.fixture
def pg() -> Iterator[psycopg.Connection]:
    """A connection inside a transaction that is always rolled back. Skips without Postgres."""
    try:
        conn = psycopg.connect(
            Settings().database_url.replace("+psycopg", "", 1), connect_timeout=3
        )
    except psycopg.OperationalError:
        pytest.skip("Postgres not reachable (docker compose up -d)")
    # open the outer transaction now: otherwise a test's first conn.transaction() is the
    # outermost block and COMMITs to the real database instead of using a savepoint
    conn.execute("SELECT 1")
    try:
        yield conn
    finally:
        conn.rollback()
        conn.close()
