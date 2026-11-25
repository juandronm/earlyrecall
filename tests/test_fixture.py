import psycopg
import pytest

from earlyrecall.config import Settings


@pytest.mark.db
def test_pg_transaction_block_does_not_reach_real_db(pg: psycopg.Connection) -> None:
    """A test's first conn.transaction() must be a savepoint, not a commit to the real DB."""
    with pg.transaction():
        pg.execute("INSERT INTO ingest_runs (source) VALUES ('leak_check')")
    url = Settings().database_url.replace("+psycopg", "", 1)
    with psycopg.connect(url) as other:
        seen = other.execute("SELECT count(*) FROM ingest_runs WHERE source = 'leak_check'")
        assert seen.fetchone() == (0,)
