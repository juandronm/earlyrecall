import psycopg
import pytest

from earlyrecall.db import EMBED_DIM


def vec(hot: int) -> str:
    """A unit vector along axis `hot`, as a pgvector literal."""
    return "[" + ",".join("1" if i == hot else "0" for i in range(EMBED_DIM)) + "]"


@pytest.mark.db
def test_vector_and_keyword_search(pg: psycopg.Connection) -> None:
    rows = [
        ("TEST-E1", vec(0), "Brake pedal went to the floor on the highway"),
        ("TEST-E2", vec(1), "Airbag light stays on after startup"),
    ]
    with pg.cursor() as cur:
        cur.executemany(
            """INSERT INTO complaint_enrichment (odino, embedding, tsv)
               VALUES (%s, %s::halfvec, to_tsvector('english', %s))""",
            rows,
        )
        cur.execute(
            """SELECT odino FROM complaint_enrichment WHERE odino LIKE 'TEST-E%%'
               ORDER BY embedding <=> %s::halfvec LIMIT 1""",
            (vec(1),),
        )
        assert cur.fetchone() == ("TEST-E2",)
        cur.execute(
            """SELECT odino FROM complaint_enrichment
               WHERE odino LIKE 'TEST-E%%' AND tsv @@ plainto_tsquery('english', 'braking')"""
        )
        assert cur.fetchall() == [("TEST-E1",)]  # stemming: braking matches brake
        cur.execute("SELECT model_versions FROM complaint_enrichment WHERE odino = 'TEST-E1'")
        assert cur.fetchone() == ({},)
