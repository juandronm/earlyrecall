import psycopg
import pytest

from earlyrecall.enrich.classify import classify_pending

START = "TEST-"  # real odinos are digits, so every test row sorts after this and real ones before


def fake_predict(texts: list[str]) -> list[set[str]]:
    return [{"SERVICE BRAKES", "SEV:CRASH"} if "brake" in t else {"AIR BAGS"} for t in texts]


@pytest.mark.db
def test_labels_pending_complaints_and_keeps_other_columns(pg: psycopg.Connection) -> None:
    pg.cursor().executemany(
        """INSERT INTO complaints (cmplid, odino, component, description, received_date, added_date)
           VALUES (%s, %s, 'UNKNOWN OR OTHER', %s, '2022-01-03', '2022-01-05')""",
        [
            ("TEST-C1", "TEST-M1", "the brake pedal went to the floor"),
            ("TEST-C2", "TEST-M2", "Airbag light stays on"),
        ],
    )
    # the embedding step already ran for M2: its output must survive
    pg.execute(
        """INSERT INTO complaint_enrichment (odino, tsv, model_versions)
           VALUES ('TEST-M2', to_tsvector('english', 'airbag'), '{"embedding": "BAAI/bge-m3"}')"""
    )

    assert classify_pending(pg, fake_predict, chunk=1, start_after=START) == 2
    rows = pg.execute(
        """SELECT odino, components, severity, tsv IS NOT NULL, model_versions
           FROM complaint_enrichment WHERE odino LIKE 'TEST-%' ORDER BY odino"""
    ).fetchall()
    clf = {"classifier": "modernbert-components"}
    assert rows == [
        ("TEST-M1", ["SERVICE BRAKES"], ["crash"], False, clf),
        ("TEST-M2", ["AIR BAGS"], [], True, {"embedding": "BAAI/bge-m3", **clf}),
    ]
    assert classify_pending(pg, fake_predict, start_after=START) == 0  # re-run: nothing left
