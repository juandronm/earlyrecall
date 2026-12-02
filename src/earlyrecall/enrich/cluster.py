"""Candidate defects: HDBSCAN over complaint embeddings within each make / model / component.

`load_corpus` reads every embedding once into a file-backed array. `build_clusters(corpus,
as_of)` then needs no database: it sees only complaints NHTSA had published by `as_of`, so
the backtest can call it for any past date. A cluster needs no stable id across dates: its
weekly history is the visible dates of its member complaints.
"""

import tempfile
import time
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from earlyrecall.db import EMBED_DIM

MIN_GROUP = 10  # shortcut: smaller groups are not clustered; count them whole if signals need it
MIN_CLUSTER = 5  # fewest similar complaints that make a candidate defect
PCA_DIMS = 32  # HDBSCAN is slow and weak in 1024 dims
N_TERMS = 4

VECTORS = """
    SELECT odino, embedding FROM complaint_enrichment
    WHERE embedding IS NOT NULL AND components IS NOT NULL AND odino > %s
    ORDER BY odino"""

# one row per complaint and group; a group's complaint is visible once a row of it is. Its model
# year is that first row's, so a row published later can't change it
MEMBERSHIP = """
    SELECT c.make, c.model, comp, e.odino, min(c.visible_date),
           (array_agg(c.model_year ORDER BY c.visible_date, c.model_year))[1]
    FROM complaint_enrichment e JOIN complaints c USING (odino), unnest(e.components) comp
    WHERE e.embedding IS NOT NULL AND c.make IS NOT NULL AND c.model IS NOT NULL
      AND e.odino > %s
    GROUP BY 1, 2, 3, 4"""

TEXTS = """
    SELECT odino, string_agg(DISTINCT description, ' ')
    FROM complaints WHERE odino = ANY(%s) GROUP BY odino"""

Group = tuple[str, str, str]  # make, model, component


@dataclass
class Corpus:
    odinos: np.ndarray  # row -> odino
    vectors: np.ndarray  # row -> embedding (float16, file-backed)
    # -> (rows, visible dates, model years; 0 = unknown), by date
    groups: dict[Group, tuple[np.ndarray, np.ndarray, np.ndarray]]
    # group -> (members seen, cluster id per member) of the last build; members only ever get
    # added as as_of grows, so the same count means the same input and the same clusters
    cache: dict[Group, tuple[int, np.ndarray]] = field(default_factory=dict)


def load_corpus(conn: psycopg.Connection, start_after: str = "") -> Corpus:
    """Every embedded, labeled complaint, read from Postgres in one pass.

    On an idle connection this sets REPEATABLE READ, so the count, the rows and the groups
    come from one snapshot even while `earlyrecall embed` is committing new rows.
    """
    if conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE:
        conn.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
    register_vector(conn)
    (n,) = conn.execute(
        "SELECT count(*) FROM complaint_enrichment"
        " WHERE embedding IS NOT NULL AND components IS NOT NULL AND odino > %s",
        (start_after,),
    ).fetchone()  # type: ignore[misc]
    # an unnamed temp file per run (~4 GB): runs can't overwrite each other's vectors, it stays
    # out of the OneDrive-synced repo, and the OS deletes it when the process ends
    tmp = tempfile.TemporaryFile()  # noqa: SIM115 - must outlive this function, as the memmap
    vectors = np.memmap(tmp, np.float16, "w+", shape=(max(n, 1), EMBED_DIM))
    odinos = []
    with conn.cursor(name="corpus") as cur:  # server-side: rows stream, never all in memory
        cur.itersize = 10_000
        cur.execute(VECTORS, (start_after,))
        for i, (odino, v) in enumerate(cur):
            vectors[i] = v.to_numpy()
            odinos.append(odino)
    row = {o: i for i, o in enumerate(odinos)}

    members: dict[Group, list[tuple[int, date, int]]] = {}
    for make, model, comp, odino, visible, year in conn.execute(MEMBERSHIP, (start_after,)):
        if odino in row:  # embedded but not yet labeled complaints are left out
            members.setdefault((make, model, comp), []).append((row[odino], visible, year or 0))
    groups = {}
    for key, pairs in members.items():
        if len(pairs) >= MIN_GROUP:
            pairs.sort(key=lambda p: p[1])
            groups[key] = (
                np.array([r for r, _, _ in pairs], dtype=np.int32),
                np.array([d for _, d, _ in pairs], dtype="datetime64[D]"),
                np.array([y for _, _, y in pairs], dtype=np.int32),
            )
    return Corpus(np.array(odinos, dtype=object), vectors, groups)


def cluster_ids(vectors: np.ndarray) -> np.ndarray:
    """Cluster id per complaint, -1 = no cluster."""
    from sklearn.cluster import HDBSCAN
    from sklearn.decomposition import PCA

    dims = min(PCA_DIMS, len(vectors) - 1)
    reduced = PCA(dims, random_state=0).fit_transform(vectors.astype(np.float32))
    ids = HDBSCAN(min_cluster_size=MIN_CLUSTER, copy=True).fit_predict(reduced)
    if (ids == -1).all():  # by default HDBSCAN never returns the whole group as one cluster
        single = HDBSCAN(min_cluster_size=MIN_CLUSTER, copy=True, allow_single_cluster=True)
        ids = single.fit_predict(reduced)
    return ids


def build_clusters(corpus: Corpus, as_of: date) -> list[dict[str, Any]]:
    """Every cluster as of `as_of`: make, model, component, member odinos, their visible
    dates and model years (no labels)."""
    cutoff = np.datetime64(as_of, "D")
    out, done, t0 = [], 0, time.perf_counter()
    for key, (rows, visible, years) in corpus.groups.items():
        n = int(np.searchsorted(visible, cutoff, side="right"))  # visible is sorted
        if n < MIN_GROUP:
            continue
        cached = corpus.cache.get(key)
        if cached is None or cached[0] != n:
            vecs = corpus.vectors[np.sort(rows[:n])]  # sorted rows: sequential reads
            ids = np.empty(n, dtype=np.int64)
            ids[np.argsort(rows[:n])] = cluster_ids(vecs)  # back to the group's order
            corpus.cache[key] = cached = (n, ids)
            done += 1
        ids = cached[1]
        make, model, component = key
        for k in sorted(set(ids.tolist()) - {-1}):
            mask = ids == k
            odinos = corpus.odinos[rows[:n][mask]].tolist()
            # sorted, all <= as_of: the weekly-count input
            out.append(
                dict(
                    make=make,
                    model=model,
                    component=component,
                    odinos=odinos,
                    visible=visible[:n][mask],
                    years=years[:n][mask],
                )
            )
    print(
        f"as of {as_of}: {len(out):,} clusters, {done:,} groups re-clustered, "
        f"{time.perf_counter() - t0:.0f}s"
    )
    return out


def top_terms(texts: list[str], ids: np.ndarray) -> dict[int, str]:
    """Label per cluster: terms much more common in it than in its group (KL contribution)."""
    from sklearn.feature_extraction.text import CountVectorizer

    vec = CountVectorizer(stop_words="english", token_pattern=r"(?u)\b[a-zA-Z]{3,}\b")
    clusters = sorted(set(ids.tolist()) - {-1})
    try:
        counts = vec.fit_transform(texts)
    except ValueError:  # no usable words at all
        return {k: "" for k in clusters}
    terms = vec.get_feature_names_out()
    p_group = np.asarray(counts.sum(axis=0)).ravel() + 1.0
    p_group /= p_group.sum()
    labels = {}
    for k in clusters:
        p = np.asarray(counts[ids == k].sum(axis=0)).ravel() + 1e-9
        p /= p.sum()
        top = np.argsort(-(p * np.log(p / p_group)))[:N_TERMS]
        labels[k] = " / ".join(terms[top])
    return labels


def label_clusters(conn: psycopg.Connection, corpus: Corpus, as_of: date) -> list[dict[str, Any]]:
    """`build_clusters` plus a top-terms label per cluster (reads texts: for saving, not the
    backtest)."""
    clusters = build_clusters(corpus, as_of)
    by_group: dict[Group, list[dict[str, Any]]] = {}
    for c in clusters:
        by_group.setdefault((c["make"], c["model"], c["component"]), []).append(c)
    cutoff = np.datetime64(as_of, "D")
    for key, cs in by_group.items():
        rows, visible, _ = corpus.groups[key]
        group = corpus.odinos[rows[: int(np.searchsorted(visible, cutoff, side="right"))]]
        texts = dict(conn.execute(TEXTS, (group.tolist(),)).fetchall())
        ids = np.full(len(group), -1)
        where = {o: i for i, o in enumerate(group)}
        for k, c in enumerate(cs):
            ids[[where[o] for o in c["odinos"]]] = k
        for k, label in top_terms([texts.get(o) or "" for o in group], ids).items():
            cs[k]["label"] = label
    return clusters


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
