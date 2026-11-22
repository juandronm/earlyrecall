import psycopg
import pytest

from earlyrecall.enrich.extract import Entity, extract_pending

START = "TEST-"  # real odinos are digits, so every test row sorts after this and real ones before


@pytest.mark.db
def test_entities_filled_once_and_other_outputs_kept(pg: psycopg.Connection) -> None:
    pg.cursor().executemany(
        """INSERT INTO complaints (cmplid, odino, description, received_date, added_date)
           VALUES (%s, %s, %s, '2022-01-03', '2022-01-05')""",
        [
            ("TEST-C1", "TEST-X1", "brake pedal went to the floor on the highway"),
            ("TEST-C2", "TEST-X2", "airbag light on"),
            ("TEST-C3", "TEST-X3", "   "),  # no text: skipped
        ],
    )
    pg.execute(
        """INSERT INTO complaint_enrichment (odino, components, model_versions)
           VALUES ('TEST-X2', '{AIR BAGS}', '{"classifier": "nhtsa"}')"""
    )
    seen: list[str] = []

    def fake(texts: list[str]) -> list[list[Entity]]:
        seen.extend(texts)
        return [
            [{"text": t[:5], "label": "vehicle component", "start": 0, "end": 5}] for t in texts
        ]

    assert extract_pending(pg, fake, chunk=2, start_after=START) == 2
    assert seen == ["brake pedal went to the floor on the highway", "airbag light on"]
    rows = pg.execute(
        """SELECT odino, entities, components, model_versions FROM complaint_enrichment
           WHERE odino LIKE 'TEST-X%' ORDER BY odino"""
    ).fetchall()
    gliner = "urchade/gliner_medium-v2.1"
    assert rows == [
        (
            "TEST-X1",
            [{"text": "brake", "label": "vehicle component", "start": 0, "end": 5}],
            None,
            {"entities": gliner},
        ),
        (
            "TEST-X2",
            [{"text": "airba", "label": "vehicle component", "start": 0, "end": 5}],
            ["AIR BAGS"],
            {"classifier": "nhtsa", "entities": gliner},
        ),
    ]
    assert extract_pending(pg, fake, start_after=START) == 0  # re-run: nothing left
