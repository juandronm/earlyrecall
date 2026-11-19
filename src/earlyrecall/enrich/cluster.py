"""Candidate defects: HDBSCAN over complaint embeddings within each make / model / component.

`build_clusters(conn, as_of)` sees only complaints NHTSA had published by `as_of`, so the
backtest can call it for any past date. A cluster needs no stable id across dates: its weekly
history is the visible dates of its member complaints.
"""

import time
from datetime import date
from typing import Any

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

MIN_GROUP = 10  # shortcut: smaller groups are not clustered; count them whole if signals need it
MIN_CLUSTER = 5  # fewest similar complaints that make a candidate defect
PCA_DIMS = 32  # HDBSCAN is slow and weak in 1024 dims
N_TERMS = 4

# make / model / component groups with enough embedded complaints visible on as_of
GROUPS = """
    SELECT c.make, c.model, comp
    FROM complaint_enrichment e JOIN complaints c USING (odino), unnest(e.components) comp
    WHERE e.embedding IS NOT NULL AND c.visible_date <= %(as_of)s
      AND c.make IS NOT NULL AND c.model IS NOT NULL
    GROUP BY 1, 2, 3
    HAVING count(DISTINCT e.odino) >= %(min)s
    ORDER BY 1, 2, 3"""

MEMBERS = """
    SELECT e.odino, e.embedding, string_agg(DISTINCT c.description, ' ')
    FROM complaint_enrichment e JOIN complaints c USING (odino)
    WHERE c.make = %s AND c.model = %s AND %s = ANY(e.components)
      AND e.embedding IS NOT NULL AND c.visible_date <= %s
    GROUP BY e.odino
    ORDER BY e.odino"""


def cluster_group(vectors: np.ndarray, texts: list[str]) -> tuple[np.ndarray, dict[int, str]]:
    """Cluster id per complaint (-1 = no cluster) and a top-terms label per cluster."""
    from sklearn.cluster import HDBSCAN
    from sklearn.decomposition import PCA
    from sklearn.feature_extraction.text import CountVectorizer

    dims = min(PCA_DIMS, len(vectors) - 1)
    reduced = PCA(dims, random_state=0).fit_transform(vectors.astype(np.float32))
    ids = HDBSCAN(min_cluster_size=MIN_CLUSTER, copy=True).fit_predict(reduced)

    # label: terms much more common in the cluster than in its group (KL contribution)
    vec = CountVectorizer(stop_words="english", token_pattern=r"(?u)\b[a-zA-Z]{3,}\b")
    try:
        counts = vec.fit_transform(texts)
    except ValueError:  # no usable words at all
        return ids, {int(k): "" for k in set(ids) - {-1}}
    terms = vec.get_feature_names_out()
    p_group = np.asarray(counts.sum(axis=0)).ravel() + 1.0
    p_group /= p_group.sum()
    labels = {}
    for k in sorted(set(ids) - {-1}):
        p = np.asarray(counts[ids == k].sum(axis=0)).ravel() + 1e-9
        p /= p.sum()
        top = np.argsort(-(p * np.log(p / p_group)))[:N_TERMS]
        labels[int(k)] = " / ".join(terms[top])
    return ids, labels


def group_members(
    conn: psycopg.Connection, as_of: date, make: str, model: str, component: str
) -> list[tuple[str, Any, str]]:
    """(odino, embedding, text) of one group's complaints visible on as_of."""
    register_vector(conn)
    return conn.execute(MEMBERS, (make, model, component, as_of)).fetchall()


def build_clusters(conn: psycopg.Connection, as_of: date) -> list[dict[str, Any]]:
    """Every cluster as of `as_of`: make, model, component, label and member odinos."""
    groups = conn.execute(GROUPS, {"as_of": as_of, "min": MIN_GROUP}).fetchall()
    out, t0 = [], time.perf_counter()
    for n, (make, model, component) in enumerate(groups, 1):
        rows = group_members(conn, as_of, make, model, component)  # >= MIN_GROUP, as GROUPS
        ids, labels = cluster_group(
            np.stack([v.to_numpy() for _, v, _ in rows]), [t or "" for *_, t in rows]
        )
        for k, label in labels.items():
            members = [odino for (odino, _, _), i in zip(rows, ids, strict=True) if i == k]
            out.append(
                {
                    "make": make,
                    "model": model,
                    "component": component,
                    "label": label,
                    "odinos": members,
                }
            )
        if n % 500 == 0:
            took = time.perf_counter() - t0
            print(f"{n:,}/{len(groups):,} groups, {len(out):,} clusters, {took:.0f}s")
    return out


def save_clusters(conn: psycopg.Connection, as_of: date, clusters: list[dict[str, Any]]) -> None:
    """Replace the stored clusters with this build, in one transaction."""
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("DELETE FROM clusters")  # members go with them (ON DELETE CASCADE)
        for c in clusters:
            cur.execute(
                """INSERT INTO clusters (make, model, component, label, size, as_of)
                   VALUES (%s, %s, %s, %s, %s, %s) RETURNING id""",
                (c["make"], c["model"], c["component"], c["label"], len(c["odinos"]), as_of),
            )
            (cid,) = cur.fetchone()  # type: ignore[misc]
            cur.executemany(
                "INSERT INTO cluster_members (cluster_id, odino) VALUES (%s, %s)",
                [(cid, o) for o in c["odinos"]],
            )
