"""Fine-tune ModernBERT as a multi-label component + severity classifier.

    uv run python -m evals.train_classifier --prepare   # step 5a: build train/val files

Split by visible_date so the model never trains on the test years:
train 2017-2021, validation 2022, test = evals/data/classify_test.jsonl (2023-2024).
"""

import argparse
import json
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
    return json.loads(LABELS.read_text(encoding="utf-8")) + SEVERITY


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
) -> list[dict]:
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true", help="sample train/val from Postgres")
    args = ap.parse_args()
    if args.prepare or not TRAIN.exists():
        prepare()


if __name__ == "__main__":
    main()
