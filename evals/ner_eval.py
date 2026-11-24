"""Span F1 of GLiNER against hand-labeled complaints.

    uv run --extra ml python -m evals.ner_eval --draft   # write ner_gold.jsonl to hand-correct
    uv run python -m evals.ner_eval --fill               # add start/end to hand-added entities
    uv run --extra ml python -m evals.ner_eval           # score against the corrected file

The gold set is the first N complaints of the classifier test set (2023-2024). Each line is
{"odino", "text", "entities": [{"start", "end", "label", "text"}]}: fix spans and labels by hand,
delete wrong ones, add missed ones. A span counts only on an exact (start, end, label) match.
A hand-added entity can be just {"label", "text"}: --fill puts it at the first place its text
appears that no other entity covers. Set start/end by hand when it means a later occurrence.

Labeling rules (exact-match scoring punishes inconsistency, so apply them to every row):
- Spans leave out leading articles and possessives: "brake pedal", not "the brake pedal".
- vehicle component: a physical part or system of the vehicle ("brake pedal", "air bag").
  Recall campaign references such as "24V404000 (Electrical System)" are not components.
- failure mode: what went wrong, without the part ("went to the floor", "stalled",
  "caught fire"). The part gets its own vehicle component span.
- injury: harm to a person ("whiplash", "burns"). A crash with nobody hurt is not one.
- driving condition: speed, road, weather or maneuver ("at 65 mph", "on the highway",
  "in the rain", "while turning left"). Plain "while driving" is not one.
- A crash is an outcome, not a failure mode.
- Every mention is labeled, not just the first one. Hypotheticals ("could cause a fire") are not:
  in a hypothetical clause, label the parts but not the failure, injury or condition.
- Child car seats are equipment, not vehicle parts: label their failures, not their parts.
  The vehicle's own belts and seats stay components.
- Questions from the NHTSA complaint form ("Were there any warning lamps, ...") are
  template text, not mentions. Label only the owner's answers.
- Warning lights count as vehicle components ("check engine light"); dashboard messages do not.
- Spans never overlap; when two would, keep the more specific one ("no brakes" is one
  failure mode, not a failure mode plus a component).
"""

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

from earlyrecall.enrich.extract import LABELS, MODEL, load_gliner

DATA = Path("evals/data")
GOLD = DATA / "ner_gold.jsonl"
SOURCE = DATA / "classify_test.jsonl"
REPORT = Path("evals/reports/ner_eval.json")

Span = tuple[int, int, str]


def span_f1(gold: list[set[Span]], pred: list[set[Span]]) -> dict[str, Any]:
    """Micro precision / recall / F1 over exact spans, overall and per label."""

    def prf(tp: int, n_pred: int, n_gold: int) -> dict[str, float]:
        p = tp / n_pred if n_pred else 0.0
        r = tp / n_gold if n_gold else 0.0
        return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}

    out: dict[str, Any] = {}
    for label in [None, *LABELS]:
        tp = n_pred = n_gold = 0
        for g, p in zip(gold, pred, strict=True):
            g = {s for s in g if label in (None, s[2])}
            p = {s for s in p if label in (None, s[2])}
            tp, n_pred, n_gold = tp + len(g & p), n_pred + len(p), n_gold + len(g)
        out[label or "all"] = {**prf(tp, n_pred, n_gold), "support": n_gold}
    return out


def spans(entities: list[dict[str, Any]]) -> set[Span]:
    return {(e["start"], e["end"], e["label"]) for e in entities}


def gold_spans(row: dict[str, Any]) -> set[Span]:
    """Spans of one hand-labeled row; stops on offsets that do not cover the entity's text."""
    for e in row["entities"]:
        if row["text"][e["start"] : e["end"]] != e["text"]:
            raise SystemExit(f"odino {row['odino']}: offsets {e['start']}-{e['end']} miss {e!r}")
    return spans(row["entities"])


def fill_offsets(row: dict[str, Any]) -> None:
    """Give entities without start/end the first whole-word occurrence of their text not taken."""
    taken = [(e["start"], e["end"]) for e in row["entities"] if "start" in e]
    for e in row["entities"]:
        if "start" in e:
            continue
        word = re.compile(rf"(?<!\w){re.escape(e['text'])}(?!\w)")  # "brake" never inside "brakes"
        free = (
            m
            for m in word.finditer(row["text"])
            if not any(a < m.end() and m.start() < b for a, b in taken)
        )
        if (m := next(free, None)) is None:
            raise SystemExit(f"odino {row['odino']}: no free {e['text']!r} in the text")
        e["start"], e["end"] = m.span()
        taken.append(m.span())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--draft", action="store_true", help="write model output to hand-correct")
    parser.add_argument("--fill", action="store_true", help="add offsets to hand-added entities")
    parser.add_argument("-n", type=int, default=300)
    args = parser.parse_args()

    if args.fill:
        rows = [json.loads(line) for line in GOLD.open(encoding="utf-8")]
        for r in rows:
            fill_offsets(r)
            gold_spans(r)
        tmp = GOLD.with_suffix(".tmp")  # write aside, then swap, so a crash never truncates labels
        tmp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        tmp.replace(GOLD)
        print(f"filled offsets in {GOLD}")
        return

    extract = load_gliner()

    if args.draft:
        if GOLD.exists():  # never overwrite hand labels
            raise SystemExit(f"{GOLD} exists; delete it first to start a new draft")
        rows = [json.loads(line) for line in SOURCE.open(encoding="utf-8")][: args.n]
        ents = extract([r["text"] for r in rows])
        with GOLD.open("w", encoding="utf-8") as f:
            for r, e in zip(rows, ents, strict=True):
                e = [{k: x[k] for k in ("start", "end", "label", "text")} for x in e]
                f.write(json.dumps({"odino": r["odino"], "text": r["text"], "entities": e}) + "\n")
        print(f"wrote {len(rows)} drafts to {GOLD}: correct them by hand, then run without --draft")
        return

    rows = [json.loads(line) for line in GOLD.open(encoding="utf-8")][: args.n]  # -n 100 while only rows 1-100 are corrected
    gold = [gold_spans(r) for r in rows]  # check hand labels before spending GPU time
    texts = [r["text"] for r in rows]
    extract(texts[:32])  # warm up CUDA so the timing below is steady-state
    t0 = time.perf_counter()
    pred = extract(texts)
    seconds = time.perf_counter() - t0
    report = {
        "model": MODEL,
        "n": len(rows),
        "gpu_s_per_1k": 1000 * seconds / len(rows),
        "scores": span_f1(gold, [spans(p) for p in pred]),
    }
    REPORT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
