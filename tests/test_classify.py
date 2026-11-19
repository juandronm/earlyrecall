import psycopg
import pytest

from earlyrecall.enrich.classify import classify_pending

START = "TEST-"  # real odinos are digits, so every test row sorts after this and real ones before


@pytest.mark.db
def test_nhtsa_labels_win_and_model_fills_only_unlabeled(pg: psycopg.Connection) -> None:
    pg.cursor().executemany(
        """INSERT INTO complaints (cmplid, odino, component, description, crash, injured,
                                   received_date, added_date)
           VALUES (%s, %s, %s, %s, %s, %s, '2022-01-03', '2022-01-05')""",
        [
            (
                "TEST-C1",
                "TEST-M1",
                "UNKNOWN OR OTHER",
                "the brake pedal went to the floor",
                True,
                0,
            ),
            ("TEST-C2", "TEST-M2", "AIR BAGS:FRONTAL", "Airbag light stays on", False, 1),
            ("TEST-C3", "TEST-M2", "SEAT BELTS", "Airbag light stays on", None, None),
        ],
    )
    # the embedding step already ran for M2: its output must survive
    pg.execute(
        """INSERT INTO complaint_enrichment (odino, tsv, model_versions)
           VALUES ('TEST-M2', to_tsvector('english', 'airbag'), '{"embedding": "BAAI/bge-m3"}')"""
    )
    seen: list[str] = []

    def fake_predict(texts: list[str]) -> list[set[str]]:
        seen.extend(texts)
        return [{"SERVICE BRAKES", "SEV:FIRE"} for _ in texts]  # model severity is ignored

    assert classify_pending(pg, fake_predict, chunk=2, start_after=START) == 2
    assert seen == ["the brake pedal went to the floor"]  # M2 has NHTSA labels: no model call
    rows = pg.execute(
        """SELECT odino, components, severity, tsv IS NOT NULL, model_versions
           FROM complaint_enrichment WHERE odino LIKE 'TEST-%' ORDER BY odino"""
    ).fetchall()
    assert rows == [
        ("TEST-M1", ["SERVICE BRAKES"], ["crash"], False, {"classifier": "modernbert-components"}),
        (
            "TEST-M2",
            ["AIR BAGS", "SEAT BELTS"],
            ["injury"],
            True,
            {"embedding": "BAAI/bge-m3", "classifier": "nhtsa"},
        ),
    ]
    assert classify_pending(pg, fake_predict, start_after=START) == 0  # re-run: nothing left
