from datetime import date

import numpy as np
import psycopg
import pytest

from earlyrecall.db import EMBED_DIM
from earlyrecall.enrich import cluster
from earlyrecall.enrich.cluster import (
    MIN_CLUSTER,
    Corpus,
    cluster_ids,
    label_clusters,
    load_corpus,
    top_terms,
)

pytest.importorskip("sklearn")

START = "TEST-"  # real odinos are digits, so every test row sorts after this and real ones before


def blob(axis: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """n unit vectors close to one axis: complaints that describe the same failure."""
    v = rng.normal(0, 0.02, (n, EMBED_DIM))
    v[:, axis] += 1.0
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_two_failures_become_two_labeled_clusters() -> None:
    rng = np.random.default_rng(0)
    ids = cluster_ids(np.vstack([blob(0, 15, rng), blob(1, 15, rng)]))
    assert len(set(ids[:15])) == 1 and len(set(ids[15:])) == 1 and ids[0] != ids[15] != -1

    texts = ["brake pedal went to the floor while driving"] * 15
    texts += ["airbag warning light stays on while driving"] * 15
    labels = top_terms(texts, ids)
    assert "brake" in labels[int(ids[0])] and "airbag" in labels[int(ids[15])]
    assert "driving" not in labels[int(ids[0])]  # shared by the whole group: not a label term


def test_one_failure_across_the_whole_group_is_still_a_cluster() -> None:
    ids = cluster_ids(blob(0, 12, np.random.default_rng(0)))
    assert (ids == 0).sum() >= MIN_CLUSTER


def test_build_sees_only_published_complaints_and_reuses_unchanged_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(0)
    vectors = np.vstack([blob(0, 12, rng), blob(1, 12, rng)]).astype(np.float16)
    brakes, airbags = ("MAKE", "MODEL", "SERVICE BRAKES"), ("MAKE", "MODEL", "AIR BAGS")

    def dates(day: str, n: int) -> np.ndarray:
        return np.array([day] * n, dtype="datetime64[D]")

    # brakes: both failures, published in January, rows shuffled so the cluster ids must be
    # put back on the right complaints; airbags: published only in March
    shuffled = rng.permutation(24).astype(np.int32)
    corpus = Corpus(
        np.array([f"O{i:02d}" for i in range(24)], dtype=object),
        vectors,
        {
            brakes: (shuffled, dates("2022-01-05", 24), np.full(24, 2020)),
            airbags: (np.arange(12, dtype=np.int32), dates("2022-03-01", 12), np.full(12, 2020)),
        },
    )

    feb = cluster.build_clusters(corpus, date(2022, 2, 1))
    assert [c["component"] for c in feb] == ["SERVICE BRAKES"] * 2
    for c in feb:  # each cluster holds one failure only
        assert len({int(o[1:]) < 12 for o in c["odinos"]}) == 1

    calls = []
    monkeypatch.setattr(cluster, "cluster_ids", lambda v: calls.append(len(v)) or np.zeros(len(v)))
    april = cluster.build_clusters(corpus, date(2022, 4, 1))
    assert calls == [12]  # only the airbag group is new; the brake group comes from the cache
    assert sorted(c["component"] for c in april) == ["AIR BAGS"] + ["SERVICE BRAKES"] * 2
    for c in feb + april:  # member dates, ready for weekly counts
        v = c["visible"]
        assert len(v) == len(c["odinos"]) == len(c["years"]) and (v[1:] >= v[:-1]).all()
    assert all((c["visible"] <= np.datetime64("2022-02-01")).all() for c in feb)


@pytest.mark.db
def test_load_corpus_groups_labeled_complaints_and_labels_clusters(pg: psycopg.Connection) -> None:
    rng = np.random.default_rng(0)
    vectors = np.vstack([blob(0, 12, rng), blob(1, 12, rng)])
    # 12 brake complaints published in January, 12 airbag ones only in March
    rows = [
        (
            f"TEST-{i:02d}",
            "brake pedal to the floor" if i < 12 else "airbag light on",
            "2022-01-05" if i < 12 else "2022-03-01",
            "SERVICE BRAKES" if i < 12 else "AIR BAGS",
        )
        for i in range(24)
    ]
    pg.cursor().executemany(
        """INSERT INTO complaints (cmplid, odino, make, model, model_year, description,
                                   received_date, added_date)
           VALUES (%s, %s, 'TESTMAKE', 'TESTMODEL', 2020, %s, %s, %s)""",
        [(o, o, text, d, d) for o, text, d, _ in rows],
    )
    # published later with another year: must not change the year known in January
    pg.execute(
        """INSERT INTO complaints (cmplid, odino, make, model, model_year, description,
                                   received_date, added_date)
           VALUES ('TEST-00b', 'TEST-00', 'TESTMAKE', 'TESTMODEL', 2010, %s,
                   '2022-01-05', '2022-06-01')""",
        (rows[0][1],),
    )
    pg.cursor().executemany(
        "INSERT INTO complaint_enrichment (odino, components, embedding) VALUES (%s, %s, %s)",
        [(o, [comp], str(v.tolist())) for (o, _, _, comp), v in zip(rows, vectors, strict=True)],
    )
    corpus = load_corpus(pg, start_after=START)
    assert set(corpus.groups) == {
        ("TESTMAKE", "TESTMODEL", "SERVICE BRAKES"),
        ("TESTMAKE", "TESTMODEL", "AIR BAGS"),
    }
    assert all((years == 2020).all() for _, _, years in corpus.groups.values())

    feb = label_clusters(pg, corpus, date(2022, 2, 1))
    assert [c["component"] for c in feb] == ["SERVICE BRAKES"]  # airbags not published yet
    assert len(feb[0]["odinos"]) >= MIN_CLUSTER and "brake" in feb[0]["label"]


@pytest.mark.db
def test_save_replaces_previous_build(pg: psycopg.Connection) -> None:
    one = {
        "make": "M",
        "model": "X",
        "component": "ENGINE",
        "label": "stall",
        "odinos": ["TEST-M1"],
    }
    cluster.save_clusters(pg, date(2022, 1, 1), [one, {**one, "label": "noise"}])
    cluster.save_clusters(pg, date(2022, 2, 1), [one])
    assert pg.execute("SELECT label, size, as_of FROM clusters").fetchall() == [
        ("stall", 1, date(2022, 2, 1))
    ]
    assert pg.execute("SELECT count(*) FROM cluster_members").fetchone() == (1,)
