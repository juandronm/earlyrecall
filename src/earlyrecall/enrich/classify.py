"""Component + severity labels per complaint: NHTSA's own where it has them, else ModernBERT."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from earlyrecall.enrich.batch import process_pending
from earlyrecall.enrich.labels import component_label

MODEL_DIR = Path("models/modernbert-components")  # git-ignored; written by evals.train_classifier
MAX_LEN = 256  # the length the model was trained at
SEVERITY = ["SEV:CRASH", "SEV:FIRE", "SEV:INJURY", "SEV:DEATH"]

Predict = Callable[[list[str]], list[set[str]]]  # texts -> components + SEV:* labels

UPSERT = """
    INSERT INTO complaint_enrichment (odino, components, severity, model_versions)
    VALUES (%s, %s, %s, %s)
    ON CONFLICT (odino) DO UPDATE SET
        components = excluded.components,
        severity = excluded.severity,
        model_versions = complaint_enrichment.model_versions || excluded.model_versions,
        updated_at = now()"""


def decode(probs: list[float], vocab: list[str], threshold: float = 0.5) -> set[str]:
    """Labels at or above threshold; if no component passes, the most likely component."""
    out = {lb for lb, p in zip(vocab, probs, strict=True) if p >= threshold}
    comps = [i for i, lb in enumerate(vocab) if lb not in SEVERITY]
    if not out.intersection(vocab[i] for i in comps):
        out.add(vocab[max(comps, key=lambda i: probs[i])])
    return out


def load_classifier(path: Path = MODEL_DIR, batch: int = 64) -> Predict:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    gpu = torch.cuda.is_available()
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(
        path, dtype=torch.bfloat16 if gpu else torch.float32
    ).eval()
    model.to("cuda" if gpu else "cpu")
    vocab = [model.config.id2label[i] for i in range(model.config.num_labels)]

    @torch.inference_mode()
    def predict(texts: list[str]) -> list[set[str]]:
        # shortest first, so each batch pads to a similar length; results go back in input order
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out: list[set[str]] = [set()] * len(texts)
        for start in range(0, len(order), batch):
            idx = order[start : start + batch]
            enc = tok(
                [texts[i] for i in idx],
                truncation=True,
                max_length=MAX_LEN,
                padding=True,
                return_tensors="pt",
            ).to(model.device)
            probs = torch.sigmoid(model(**enc).logits.float()).tolist()
            for i, p in zip(idx, probs, strict=True):
                out[i] = decode(p, vocab)
        return out

    return predict


# NHTSA's own labels and flags for one chunk; severity order matches SEVERITY
GOLD = """
    SELECT odino, array_agg(component),
           ARRAY[bool_or(crash), bool_or(fire), max(injured) > 0, max(deaths) > 0]
    FROM complaints WHERE odino = ANY(%s) GROUP BY odino"""


def classify_pending(conn: psycopg.Connection, predict: Predict, **kw: Any) -> int:
    """Label complaints that have no components yet. `kw` goes to `process_pending`.

    NHTSA's own component labels and severity flags win: the model only fills components for
    complaints NHTSA left unlabeled (~4%), and severity always comes from the flags.
    """
    # shortcut: a retrained model in the same folder keeps this version; relabel by setting
    # components to NULL. Upgrade to a weights hash if models get retrained often.
    by_nhtsa, by_model = Jsonb({"classifier": "nhtsa"}), Jsonb({"classifier": MODEL_DIR.name})

    def work(rows: list[tuple[str, str]]) -> list[tuple[Any, ...]]:
        gold = {
            odino: (sorted({lb for c in comps if (lb := component_label(c))}), flags)
            for odino, comps, flags in conn.execute(GOLD, ([odino for odino, _ in rows],))
        }
        unlabeled = [(odino, text) for odino, text in rows if not gold[odino][0]]
        guessed = predict([text for _, text in unlabeled]) if unlabeled else []
        model = {
            odino: sorted(lb - set(SEVERITY))
            for (odino, _), lb in zip(unlabeled, guessed, strict=True)
        }
        return [
            (
                odino,
                model.get(odino) or gold[odino][0],
                [
                    s.removeprefix("SEV:").lower()
                    for s, f in zip(SEVERITY, gold[odino][1], strict=True)
                    if f
                ],
                by_model if odino in model else by_nhtsa,
            )
            for odino, _ in rows
        ]

    return process_pending(conn, "components", UPSERT, work, **kw)
