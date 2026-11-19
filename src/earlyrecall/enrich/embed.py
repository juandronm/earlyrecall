"""bge-m3 embeddings + keyword-search vectors for every complaint, in complaint_enrichment."""

from collections.abc import Callable
from typing import Any

import psycopg
from pgvector import HalfVector
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

from earlyrecall.enrich.batch import process_pending

EMBED_MODEL = "BAAI/bge-m3"
MAX_TOKENS = 512  # covers 99% of complaints whole (p99 = 466 tokens on the test set)

Encode = Callable[[list[str]], Any]  # texts -> (n, EMBED_DIM) array of unit vectors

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


def embed_pending(conn: psycopg.Connection, encode: Encode, **kw: Any) -> int:
    """Embed complaints that have no embedding yet. `kw` goes to `process_pending`."""
    register_vector(conn)
    versions = Jsonb({"embedding": EMBED_MODEL})

    def work(rows: list[tuple[str, str]]) -> list[tuple[Any, ...]]:
        vectors = encode([text for _, text in rows])
        return [
            (odino, HalfVector(v), text, versions)
            for (odino, text), v in zip(rows, vectors, strict=True)
        ]

    return process_pending(conn, "embedding", UPSERT, work, **kw)
