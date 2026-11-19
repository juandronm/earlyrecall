import numpy as np
import psycopg
import pytest

from earlyrecall.db import EMBED_DIM
from earlyrecall.enrich.embed import EMBED_MODEL, embed_pending

START = "TEST-"  # real odinos are digits, so every test row sorts after this and real ones before


def fake_encode(texts: list[str]) -> np.ndarray:
    """One unit vector per text, along an axis picked by its length."""
    out = np.zeros((len(texts), EMBED_DIM), dtype=np.float32)
    out[np.arange(len(texts)), [len(t) % EMBED_DIM for t in texts]] = 1.0
    return out


@pytest.mark.db
def test_embeds_only_pending_complaints_once(pg: psycopg.Connection) -> None:
    pg.cursor().executemany(
        """INSERT INTO complaints (cmplid, odino, component, description, received_date, added_date)
           VALUES (%s, %s, %s, %s, '2022-01-03', '2022-01-05')""",
        [
            ("TEST-C1", "TEST-M1", "SERVICE BRAKES", "Brake pedal went to the floor"),
            ("TEST-C2", "TEST-M1", "ENGINE", "Brake pedal went to the floor"),  # same complaint
            ("TEST-C5", "TEST-M1", "TIRES", "Tires worn out"),  # old style: one text per failure
            ("TEST-C3", "TEST-M2", "AIR BAGS", "Airbag light stays on"),
            ("TEST-C4", "TEST-M3", "ENGINE", "   "),  # no text: nothing to embed
        ],
    )
    # an earlier enrichment step already labeled M2: its labels must survive
    pg.execute(
        """INSERT INTO complaint_enrichment (odino, components, model_versions)
           VALUES ('TEST-M2', ARRAY['AIR BAGS'], '{"classifier": "modernbert"}')"""
    )

    assert embed_pending(pg, fake_encode, chunk=1, start_after=START) == 2
    rows = pg.execute(
        """SELECT odino, components, model_versions, embedding IS NOT NULL,
                  tsv @@ plainto_tsquery('english', 'braking tires')
           FROM complaint_enrichment WHERE odino LIKE 'TEST-%' ORDER BY odino"""
    ).fetchall()
    m2_versions = {"classifier": "modernbert", "embedding": EMBED_MODEL}
    assert rows == [
        ("TEST-M1", None, {"embedding": EMBED_MODEL}, True, True),
        ("TEST-M2", ["AIR BAGS"], m2_versions, True, False),
    ]
    assert embed_pending(pg, fake_encode, start_after=START) == 0  # re-run: nothing left
