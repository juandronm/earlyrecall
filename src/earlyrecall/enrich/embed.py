"""bge-m3 embeddings + keyword-search vectors for every complaint, written to complaint_enrichment.

Only complaints with no embedding yet are processed, so the daily run embeds just the new ones
and an interrupted backfill resumes where it stopped (each chunk commits on its own).
"""

import time
from collections.abc import Callable
from typing import Any

import psycopg
from pgvector import HalfVector
from pgvector.psycopg import register_vector

EMBED_MODEL = "BAAI/bge-m3"
MAX_TOKENS = 512  # covers 99% of complaints whole (p99 = 466 tokens on the test set)

Encode = Callable[[list[str]], Any]  # texts -> (n, EMBED_DIM) array of unit vectors

# Walks the odino index, so each chunk reads only its own rows (no full scan + sort per chunk).
NEXT_IDS = "SELECT DISTINCT odino FROM complaints WHERE odino > %s ORDER BY odino LIMIT %s"
# Old complaints (~13k) have one row per failure, each with its own text: embed all of them.
PENDING = """
    SELECT c.odino, string_agg(DISTINCT c.description, ' ')
    FROM complaints c LEFT JOIN complaint_enrichment e USING (odino)
    WHERE c.odino = ANY(%s) AND e.embedding IS NULL AND btrim(c.description) <> ''
    GROUP BY c.odino
    ORDER BY c.odino"""

UPSERT = """
    INSERT INTO complaint_enrichment (odino, embedding, tsv, model_versions)
    VALUES (%s, %s, to_tsvector('english', %s), %s)
    ON CONFLICT (odino) DO UPDATE SET
        embedding = excluded.embedding,
        tsv = excluded.tsv,
        model_versions = complaint_enrichment.model_versions || excluded.model_versions,
        updated_at = now()"""


def load_bge_m3() -> Encode:
    import torch
    from sentence_transformers import SentenceTransformer

    gpu = torch.cuda.is_available()
    model = SentenceTransformer(
        EMBED_MODEL,
        device="cuda" if gpu else "cpu",
        model_kwargs={"dtype": torch.float16 if gpu else torch.float32},
    )
    model.max_seq_length = MAX_TOKENS
    return lambda texts: model.encode(texts, batch_size=64, normalize_embeddings=True)


def embed_pending(
    conn: psycopg.Connection,
    encode: Encode,
    limit: int | None = None,
    chunk: int = 4096,
    start_after: str = "",
) -> int:
    """Embed complaints that have no embedding yet, in odino order. Returns how many were done.

    Each chunk runs in its own `conn.transaction()`: a commit on an autocommit connection,
    a savepoint inside the caller's transaction otherwise (tests roll everything back).
    """
    from psycopg.types.json import Jsonb

    register_vector(conn)
    versions = Jsonb({"embedding": EMBED_MODEL})
    done, last, t0 = 0, start_after, time.perf_counter()
    while limit is None or done < limit:
        n = chunk if limit is None else min(chunk, limit - done)
        ids = [odino for (odino,) in conn.execute(NEXT_IDS, (last, n))]
        if not ids:
            break
        last = ids[-1]
        rows = conn.execute(PENDING, (ids,)).fetchall()  # already embedded or no text: skipped
        if not rows:
            continue
        vectors = encode([text for _, text in rows])
        with conn.transaction(), conn.cursor() as cur:
            cur.executemany(
                UPSERT,
                [
                    (odino, HalfVector(v), text, versions)
                    for (odino, text), v in zip(rows, vectors, strict=True)
                ],
            )
        done += len(rows)
        print(f"embedded {done:,} complaints ({done / (time.perf_counter() - t0):.0f}/s)")
    return done
