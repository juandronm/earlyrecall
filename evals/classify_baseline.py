"""Component classification baselines, scored against NHTSA's own component labels.

    uv run python -m evals.classify_baseline --model bart [--limit 200]

The test set is built once and saved to evals/data/, so every model scores the same complaints:
N complaints (odinos) visible in 2023-2024, the years the fine-tuned model will be tested on.
A complaint with several components has several gold labels; it is scored as a set.
"""

import argparse
import json
import time
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import psycopg

from earlyrecall.config import Settings
from earlyrecall.enrich.labels import component_label

DATA = Path("evals/data")
TEST_SET = DATA / "classify_test.jsonl"
LABELS = DATA / "classify_labels.json"
REPORT = Path("evals/reports/classify_baseline.json")
WINDOW = ("2023-01-01", "2024-12-31")
MIN_SUPPORT = 20  # labels with fewer test examples are left out of macro-F1 (too noisy)


def build_test_set(conn: psycopg.Connection, n: int = 2000, seed: int = 0) -> None:
    """Sample n labeled complaints from WINDOW and save them with the window's label list."""
    rows = conn.execute(
        """SELECT odino, array_agg(component), max(description)
           FROM complaints WHERE visible_date BETWEEN %s AND %s
           GROUP BY odino ORDER BY md5(odino || %s::text) LIMIT %s""",
        (*WINDOW, seed, n * 2),  # 2x: some are dropped below for having no label or no text
    ).fetchall()
    cases = []
    for odino, components, text in rows:
        gold = sorted({lb for c in components if (lb := component_label(c))})
        if gold and text and text.strip():
            cases.append({"odino": odino, "text": text, "labels": gold})
    if len(cases) < n:
        raise RuntimeError(f"only {len(cases)} labeled complaints found, need {n}")
    labels = sorted(
        {
            lb
            for (c,) in conn.execute(
                "SELECT DISTINCT component FROM complaints WHERE visible_date BETWEEN %s AND %s",
                WINDOW,
            )
            if (lb := component_label(c))
        }
    )
    DATA.mkdir(parents=True, exist_ok=True)
    with TEST_SET.open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(c) + "\n" for c in cases[:n])
    LABELS.write_text(json.dumps(labels, indent=1), encoding="utf-8")


def score(gold: list[set[str]], pred: list[set[str]]) -> dict[str, Any]:
    """Set-based F1 per label; macro-F1 over labels with at least MIN_SUPPORT gold examples."""
    tp: Counter[str] = Counter()
    fp: Counter[str] = Counter()
    fn: Counter[str] = Counter()
    for g, p in zip(gold, pred, strict=True):
        tp.update(g & p)
        fp.update(p - g)
        fn.update(g - p)
    support = Counter(lb for g in gold for lb in g)

    def f1(t: int, f_p: int, f_n: int) -> float:
        return 2 * t / (2 * t + f_p + f_n) if t else 0.0

    scored = sorted(lb for lb, s in support.items() if s >= MIN_SUPPORT)
    per_label = {lb: round(f1(tp[lb], fp[lb], fn[lb]), 4) for lb in scored}
    return {
        "macro_f1": round(sum(per_label.values()) / len(per_label), 4) if per_label else 0.0,
        "micro_f1": round(f1(sum(tp.values()), sum(fp.values()), sum(fn.values())), 4),
        "hit_rate": round(sum(bool(g & p) for g, p in zip(gold, pred, strict=True)) / len(gold), 4),
        "per_label_f1": per_label,
        "unscored_labels": sorted(lb for lb, s in support.items() if s < MIN_SUPPORT),
    }


# A loader builds the model (not timed) and returns the batch predict function (timed).
Predict = Callable[[list[str]], list[set[str]]]


def load_bart(labels: list[str], gpu: bool) -> Predict:
    """Zero-shot NLI, top-1 label."""
    import torch
    from transformers import pipeline

    clf = pipeline(
        "zero-shot-classification",
        model="facebook/bart-large-mnli",
        device=0 if gpu else -1,
        dtype=torch.float16 if gpu else torch.float32,
    )
    by_name = {lb.lower(): lb for lb in labels}  # NLI reads lower case better than CAPS

    def predict(texts: list[str]) -> list[set[str]]:
        outs: Iterable[dict[str, Any]] = clf(
            texts,
            candidate_labels=list(by_name),
            hypothesis_template="This vehicle complaint is about the {}.",
            batch_size=32,
        )
        return [{by_name[o["labels"][0]]} for o in outs]

    return predict


QWEN_PROMPT = """You label US vehicle safety complaints with NHTSA component categories.
Pick the 1 to 3 categories the complaint is about, most important first, using only these names:
{labels}
Answer as JSON."""


def load_qwen(labels: list[str], gpu: bool) -> Predict:
    """Prompted LLM on an OpenAI-compatible server (Ollama now, vLLM later), JSON-schema output."""
    import httpx

    s = Settings()
    try:
        httpx.get(f"{s.llm_base_url}/models", timeout=3).raise_for_status()
    except httpx.HTTPError as e:
        raise SystemExit(f"LLM server not reachable at {s.llm_base_url} ({e}); skipping.") from e
    system = QWEN_PROMPT.format(labels="\n".join(labels))
    schema = {
        "type": "object",
        "properties": {
            "components": {
                "type": "array",
                "items": {"enum": labels},
                "minItems": 1,
                "maxItems": 3,
            }
        },
        "required": ["components"],
    }
    client = httpx.Client(base_url=s.llm_base_url, timeout=120)

    def one(text: str) -> set[str]:
        r = client.post(
            "/chat/completions",
            json={
                "model": s.llm_model,
                "temperature": 0,
                "reasoning_effort": "none",  # Qwen3 thinks by default; /no_think is ignored
                # the JSON grammar does not stop repeats on its own; 3 labels fit in ~60 tokens
                "max_tokens": 100,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": text},
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "label", "schema": schema},
                },
            },
        )
        r.raise_for_status()
        try:
            out = json.loads(r.json()["choices"][0]["message"]["content"])["components"]
        except (KeyError, ValueError, TypeError):
            return set()  # unparseable answer counts as a wrong prediction
        return {lb for lb in out if lb in labels}

    def predict(texts: list[str]) -> list[set[str]]:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(4) as pool:  # the server batches concurrent requests
            return list(pool.map(one, texts))

    return predict


def load_modernbert(labels: list[str], gpu: bool) -> Predict:
    """The fine-tuned multi-label model from evals.train_classifier; severity labels are dropped."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from evals.train_classifier import MAX_LEN, OUT, SEVERITY, decode  # lazy: it imports us

    tok = AutoTokenizer.from_pretrained(OUT)
    model = AutoModelForSequenceClassification.from_pretrained(
        OUT, dtype=torch.bfloat16 if gpu else torch.float32
    ).eval()
    model.to("cuda" if gpu else "cpu")
    vocab = [model.config.id2label[i] for i in range(model.config.num_labels)]

    @torch.inference_mode()
    def predict(texts: list[str]) -> list[set[str]]:
        out: list[set[str]] = []
        for i in range(0, len(texts), 64):
            enc = tok(
                texts[i : i + 64],
                truncation=True,
                max_length=MAX_LEN,
                padding=True,
                return_tensors="pt",
            ).to(model.device)
            probs = torch.sigmoid(model(**enc).logits.float()).tolist()
            out += [decode(p, vocab) - set(SEVERITY) for p in probs]
        return out

    return predict


MODELS: dict[str, tuple[str, Callable[[list[str], bool], Predict]]] = {
    "modernbert": ("ModernBERT-base fine-tuned (multi-label)", load_modernbert),
    "bart": ("facebook/bart-large-mnli (zero-shot, top-1)", load_bart),
    "qwen": (f"{Settings().llm_model} (prompted, 1-3 labels)", load_qwen),
}


def run(model: str, limit: int | None) -> dict[str, Any]:
    cases = [json.loads(line) for line in TEST_SET.read_text(encoding="utf-8").splitlines()]
    cases = cases[:limit] if limit else cases
    labels: list[str] = json.loads(LABELS.read_text(encoding="utf-8"))
    import torch

    gpu = torch.cuda.is_available()
    name, load = MODELS[model]
    predict = load(labels, gpu)
    start = time.perf_counter()
    pred = predict([c["text"] for c in cases])
    wall = time.perf_counter() - start
    per_1k = 1000 / len(cases)
    return {
        "model": name,
        "n": len(cases),
        "n_labels": len(labels),
        **score([set(c["labels"]) for c in cases], pred),
        "wall_s_per_1k": round(wall * per_1k, 1),
        # shortcut: one process owns the GPU for the whole run, so GPU-seconds = wall time
        "gpu_s_per_1k": round(wall * per_1k, 1) if gpu else 0.0,
        "device": "cuda" if gpu else "cpu",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    ap.add_argument("--limit", type=int, help="score only the first N test complaints")
    ap.add_argument("--rebuild", action="store_true", help="re-sample the test set from Postgres")
    args = ap.parse_args()

    if args.rebuild or not TEST_SET.exists():
        with psycopg.connect(Settings().database_url.replace("+psycopg", "", 1)) as conn:
            build_test_set(conn)
    result = run(args.model, args.limit)
    report = json.loads(REPORT.read_text(encoding="utf-8")) if REPORT.exists() else {}
    report[args.model if not args.limit else f"{args.model}@{args.limit}"] = result
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=1), encoding="utf-8")

    print("| model | n | macro-F1 | micro-F1 | hit rate | s / 1k | GPU-s / 1k |")
    print("|---|---|---|---|---|---|---|")
    for r in report.values():
        print(
            f"| {r['model']} | {r['n']} | {r['macro_f1']} | {r['micro_f1']} | {r['hit_rate']} "
            f"| {r['wall_s_per_1k']} | {r['gpu_s_per_1k']} |"
        )


if __name__ == "__main__":
    main()
