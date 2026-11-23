"""Entities per complaint (component, failure mode, injury, driving condition), zero-shot GLiNER."""

from collections.abc import Callable
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from earlyrecall.enrich.batch import process_pending

MODEL = "urchade/gliner_medium-v2.1"
LABELS = ["vehicle component", "failure mode", "injury", "driving condition"]
THRESHOLD = 0.5

Entity = dict[str, Any]  # text, label, start, end (characters), score
Extract = Callable[[list[str]], list[list[Entity]]]

UPSERT = """
    INSERT INTO complaint_enrichment (odino, entities, model_versions)
    VALUES (%s, %s, %s)
    ON CONFLICT (odino) DO UPDATE SET
        entities = excluded.entities,
        model_versions = complaint_enrichment.model_versions || excluded.model_versions,
        updated_at = now()"""


def load_gliner(batch: int = 32) -> Extract:
    import torch
    from gliner import GLiNER

    model = GLiNER.from_pretrained(MODEL)
    model.to("cuda" if torch.cuda.is_available() else "cpu")

    def extract(texts: list[str]) -> list[list[Entity]]:
        # shortcut: GLiNER reads ~384 words, so entities past that are missed; chunk the text
        # with offsets if long complaints turn out to matter
        # shortest first, so each batch pads to a similar length; results go back in input order
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        found = model.inference(
            [texts[i] for i in order], LABELS, threshold=THRESHOLD, batch_size=batch
        )
        out: list[list[Entity]] = [[] for _ in texts]
        keep = ("text", "label", "start", "end")
        for i, ents in zip(order, found, strict=True):
            out[i] = [
                {**{k: e[k] for k in keep}, "score": round(float(e["score"]), 3)} for e in ents
            ]
        return out

    return extract


def extract_pending(conn: psycopg.Connection, extract: Extract, **kw: Any) -> int:
    """Fill `entities` for complaints that have none yet. `kw` goes to `process_pending`."""
    version = Jsonb({"entities": MODEL})

    def work(rows: list[tuple[str, str]]) -> list[tuple[Any, ...]]:
        ents = extract([text for _, text in rows])
        return [(odino, Jsonb(e), version) for (odino, _), e in zip(rows, ents, strict=True)]

    return process_pending(conn, "entities", UPSERT, work, **kw)
