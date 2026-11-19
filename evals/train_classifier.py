"""Fine-tune ModernBERT as a multi-label component + severity classifier.

    uv run python -m evals.train_classifier --prepare   # build train/val files (needs Postgres)
    uv run python -m evals.train_classifier --train [--limit 5000 --epochs 1]  # smoke run

Split by visible_date so the model never trains on the test years:
train 2017-2021, validation 2022, test = evals/data/classify_test.jsonl (2023-2024).
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import psycopg

from earlyrecall.config import Settings
from earlyrecall.enrich.labels import component_label
from evals.classify_baseline import LABELS, TEST_SET

CACHE = Path("data/cache/classify")  # git-ignored; rebuilt with --prepare
TRAIN, VAL = CACHE / "train.jsonl", CACHE / "val.jsonl"
# train starts 2017: older years have almost no driver-assist (FCA, lane, back-over) complaints
SPLITS = {TRAIN: ("2017-01-01", "2021-12-31", 150_000), VAL: ("2022-01-01", "2022-12-31", 5_000)}
SEVERITY = ["SEV:CRASH", "SEV:FIRE", "SEV:INJURY", "SEV:DEATH"]
# Driver-assist complaints grew after 2021 (FCA is ~6% of test, <1% of 2017-2021), so training
# takes every one of them first (~3.5k) and fills the rest at random. Validation is not boosted.
BOOST = ["FORWARD COLLISION AVOIDANCE", "LANE DEPARTURE", "BACK OVER PREVENTION"]


def vocab() -> list[str]:
    """Output order of the model: the test-window components, then the severity labels."""
    components: list[str] = json.loads(LABELS.read_text(encoding="utf-8"))
    return components + SEVERITY


def encode(labels: list[str], vocab: list[str]) -> list[float]:
    """Multi-hot target vector for BCE loss."""
    on = set(labels)
    return [1.0 if lb in on else 0.0 for lb in vocab]


def decode(probs: list[float], vocab: list[str], threshold: float = 0.5) -> set[str]:
    """Labels at or above threshold; if no component passes, the most likely component."""
    out = {lb for lb, p in zip(vocab, probs, strict=True) if p >= threshold}
    comps = [i for i, lb in enumerate(vocab) if lb not in SEVERITY]
    if not out.intersection(vocab[i] for i in comps):
        out.add(vocab[max(comps, key=lambda i: probs[i])])
    return out


def sample(
    conn: psycopg.Connection,
    start: str,
    end: str,
    n: int,
    known: set[str],
    boost: list[str] | None = None,
) -> list[dict[str, Any]]:
    """n complaints visible in [start, end], seeded order, with component + severity labels.

    Complaints with a top-level component in `boost` come first, then the seeded random rest.
    """
    rows = conn.execute(
        """SELECT odino, array_agg(component), max(description),
                  bool_or(crash), bool_or(fire), max(injured) > 0, max(deaths) > 0
           FROM complaints WHERE visible_date BETWEEN %s AND %s
           GROUP BY odino
           ORDER BY bool_or(split_part(component, ':', 1) = ANY(%s)) DESC, md5(odino)
           LIMIT %s""",
        (start, end, boost or [], int(n * 1.5)),  # extra: some have no usable label or no text
    ).fetchall()
    cases = []
    for odino, components, text, *flags in rows:
        # labels the test window never uses can't be scored, so they are not trained on
        comps = sorted({lb for c in components if (lb := component_label(c)) in known})
        if comps and text and text.strip():
            sev = [s for s, f in zip(SEVERITY, flags, strict=True) if f]
            cases.append({"odino": odino, "text": text, "labels": comps + sev})
    if len(cases) < n:
        raise RuntimeError(f"only {len(cases)} usable complaints in {start}..{end}, need {n}")
    return cases[:n]


def prepare() -> None:
    known = set(vocab()) - set(SEVERITY)
    test_ids = {
        json.loads(line)["odino"] for line in TEST_SET.read_text(encoding="utf-8").splitlines()
    }
    CACHE.mkdir(parents=True, exist_ok=True)
    with psycopg.connect(Settings().database_url.replace("+psycopg", "", 1)) as conn:
        for path, (start, end, n) in SPLITS.items():
            cases = sample(conn, start, end, n, known, BOOST if path == TRAIN else None)
            random.Random(0).shuffle(cases)  # boosted rows come first; keep --limit prefixes fair
            assert not test_ids & {c["odino"] for c in cases}, "test complaint leaked into training"
            with path.open("w", encoding="utf-8") as f:
                f.writelines(json.dumps(c) + "\n" for c in cases)
            counts = Counter(lb for c in cases for lb in c["labels"])
            print(f"\n{path.name}: {len(cases)} complaints ({start}..{end})")
            for lb, k in counts.most_common():
                print(f"  {k:7d}  {lb}")
    print(f"\ntest: {len(test_ids)} complaints ({TEST_SET})")


def load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


BASE_MODEL = "answerdotai/ModernBERT-base"
OUT = Path("models/modernbert-components")  # git-ignored
MAX_LEN = 256


def train(limit: int | None, epochs: float, out: Path) -> None:
    import mlflow
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        EvalPrediction,
        Trainer,
        TrainingArguments,
    )

    from evals.classify_baseline import score

    labels = vocab()
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)

    def encoded(path: Path) -> list[dict[str, Any]]:
        cases = load(path)[:limit] if limit else load(path)
        enc = tok([c["text"] for c in cases], truncation=True, max_length=MAX_LEN)
        cut = sum(len(ids) == MAX_LEN for ids in enc["input_ids"]) / len(cases)
        print(f"{path.name}: {len(cases)} complaints, {cut:.0%} cut at {MAX_LEN} tokens")
        return [
            {"input_ids": i, "attention_mask": m, "labels": encode(c["labels"], labels)}
            for i, m, c in zip(enc["input_ids"], enc["attention_mask"], cases, strict=True)
        ]

    train_set, val_set = encoded(TRAIN), encoded(VAL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=len(labels),
        problem_type="multi_label_classification",
        id2label=dict(enumerate(labels)),
        label2id={lb: i for i, lb in enumerate(labels)},
    )

    def metrics(p: EvalPrediction) -> dict[str, float]:
        probs = torch.sigmoid(torch.as_tensor(p.predictions)).tolist()
        pred = [decode(row, labels) for row in probs]
        gold = [{lb for lb, y in zip(labels, row, strict=True) if y} for row in p.label_ids]
        comp = score([g - set(SEVERITY) for g in gold], [q - set(SEVERITY) for q in pred])
        sev = score([g & set(SEVERITY) for g in gold], [q & set(SEVERITY) for q in pred])
        return {
            "macro_f1": comp["macro_f1"],
            "micro_f1": comp["micro_f1"],
            "hit_rate": comp["hit_rate"],
            "severity_macro_f1": sev["macro_f1"],
            "fca_f1": comp["per_label_f1"].get("FORWARD COLLISION AVOIDANCE", 0.0),
        }

    # sqlite inside the git-ignored mlruns/; view with: mlflow ui --backend-store-uri <same>
    mlflow.set_tracking_uri("sqlite:///mlruns/mlflow.db")
    mlflow.set_experiment("component-classifier")
    Path("mlruns").mkdir(exist_ok=True)
    steps = max(len(train_set) // 32 // 10, 10)  # ~10 evals per epoch
    args = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=16,
        gradient_accumulation_steps=2,  # effective batch 32
        per_device_eval_batch_size=64,
        learning_rate=5e-5,
        warmup_steps=0.05,  # transformers 5: a float < 1 is a ratio of total steps
        weight_decay=0.01,
        lr_scheduler_type="linear",
        bf16=True,
        eval_strategy="steps",
        eval_steps=steps,
        save_strategy="steps",
        save_steps=steps,
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        logging_steps=50,
        report_to=["mlflow"],
        run_name=f"modernbert-{len(train_set)}",
        dataloader_num_workers=0,  # Windows: worker processes re-import torch, slower here
        seed=0,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_set,
        eval_dataset=val_set,
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=metrics,
    )
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    final = trainer.evaluate()
    peak = torch.cuda.max_memory_allocated() / 2**30
    trainer.save_model(str(out))
    tok.save_pretrained(str(out))
    print(json.dumps({**final, "peak_gpu_gb": round(peak, 2)}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true", help="sample train/val from Postgres")
    ap.add_argument("--train", action="store_true", help="fine-tune and save to models/")
    ap.add_argument("--limit", type=int, help="use only the first N train/val complaints")
    ap.add_argument("--epochs", type=float, default=2)
    args = ap.parse_args()
    if args.prepare or not TRAIN.exists():
        prepare()
    if args.train:
        # a smoke run must not overwrite the real model
        train(args.limit, args.epochs, OUT.with_name(OUT.name + "-smoke") if args.limit else OUT)


if __name__ == "__main__":
    main()
