from datetime import date

import numpy as np
import psycopg
import pytest

from earlyrecall.db import EMBED_DIM
from earlyrecall.enrich.cluster import cluster_group, group_members, save_clusters

pytest.importorskip("sklearn")


def blob(axis: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """n unit vectors close to one axis: complaints that describe the same failure."""
    v = rng.normal(0, 0.02, (n, EMBED_DIM))
    v[:, axis] += 1.0
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_two_failures_become_two_labeled_clusters() -> None:
    rng = np.random.default_rng(0)
    vectors = np.vstack([blob(0, 15, rng), blob(1, 15, rng)])
    texts = ["brake pedal went to the floor while driving"] * 15
    texts += ["airbag warning light stays on while driving"] * 15
    ids, labels = cluster_group(vectors, texts)

    assert len(labels) == 2
    assert len(set(ids[:15])) == 1 and len(set(ids[15:])) == 1 and ids[0] != ids[15]
    assert "brake" in labels[int(ids[0])] and "airbag" in labels[int(ids[15])]
    assert "driving" not in labels[int(ids[0])]  # shared by the whole group: not a label term


def vec(hot: int) -> str:
    return "[" + ",".join("1" if i == hot else "0" for i in range(EMBED_DIM)) + "]"


@pytest.mark.db
def test_group_members_respects_as_of_and_component(pg: psycopg.Connection) -> None:
    pg.cursor().executemany(
        """INSERT INTO complaints (cmplid, odino, make, model, description,
                                   received_date, added_date)
           VALUES (%s, %s, 'TESTMAKE', 'TESTMODEL', %s, %s, %s)""",
        [
            ("TEST-C1", "TEST-M1", "brakes fail", "2022-01-03", "2022-01-05"),
            ("TEST-C2", "TEST-M2", "airbag light", "2022-01-03", "2022-01-05"),
            ("TEST-C3", "TEST-M3", "brakes fail too", "2022-01-03", "2022-02-01"),  # later
        ],
    )
    pg.cursor().executemany(
        """INSERT INTO complaint_enrichment (odino, components, embedding)
           VALUES (%s, %s, %s::halfvec)""",
        [
            ("TEST-M1", ["SERVICE BRAKES", "ENGINE"], vec(0)),
            ("TEST-M2", ["AIR BAGS"], vec(1)),
            ("TEST-M3", ["SERVICE BRAKES"], vec(2)),
        ],
    )
    rows = group_members(pg, date(2022, 1, 10), "TESTMAKE", "TESTMODEL", "SERVICE BRAKES")
    assert [(o, t) for o, _, t in rows] == [("TEST-M1", "brakes fail")]  # M3 not visible yet
    assert rows[0][1].to_numpy()[0] == 1.0


@pytest.mark.db
def test_save_replaces_previous_build(pg: psycopg.Connection) -> None:
    one = {
        "make": "M",
        "model": "X",
        "component": "ENGINE",
        "label": "stall",
        "odinos": ["TEST-M1"],
    }
    save_clusters(pg, date(2022, 1, 1), [one, {**one, "label": "noise"}])
    save_clusters(pg, date(2022, 2, 1), [one])
    assert pg.execute("SELECT label, size, as_of FROM clusters").fetchall() == [
        ("stall", 1, date(2022, 2, 1))
    ]
    assert pg.execute("SELECT count(*) FROM cluster_members").fetchone() == (1,)
