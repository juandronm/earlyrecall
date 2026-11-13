# EarlyRecall

Find product-safety defects in public complaint data **before** the official recall.
EarlyRecall reads consumer safety complaints from government APIs every day, spots groups of complaints that are growing
faster than expected, and has a team of agents write a **cited safety-signal brief** for each one.
Every model is **open-weight and self-hosted**, with no closed LLM APIs.

> Status: week 0. The plan is done and no pipeline code exists yet. Full plan: [docs/PLAN.md](docs/PLAN.md).

## Why

NHTSA, FDA and CPSC receive hundreds of thousands of complaints a year. Recalls often come months after the
complaints start to cluster around the same failure (for example "2023 SUV X, brake pedal goes to floor, ABS module").
Today, safety teams at manufacturers and analysts at regulators find those clusters by hand. EarlyRecall automates
finding them early and gives the reviewer a brief in which every claim links back to a source.

## How it works

```
 ingest (daily) ─► Postgres + pgvector ─► enrich (NER, classify, embed)
                              │
                   cluster + forecast (daily)
                              │  complaints above forecast → signal
                              ▼
          LangGraph investigation graph (one run per signal)
   ┌─────────────┬───────────────────┬────────────────────┐
   Triage        Evidence            Precedent            Skeptic
                              └──────► Brief writer ─► human review queue
```

1. **Ingest:** reads complaints and recalls from the APIs. Each run starts where the last one stopped and retries when rate-limited.
2. **Enrich:** small encoder models pull out the component, failure mode and injuries from each complaint, label it, and embed it.
3. **Cluster and forecast:** groups complaints into candidate defects (HDBSCAN on embeddings), forecasts each group's volume (Chronos), and flags groups that grow faster than the forecast.
4. **Investigate:** one agent run per flagged signal.
   - **Triage:** decides whether the signal is real and merges duplicates.
   - **Evidence:** searches the complaints (keyword + vector search, then a reranker).
   - **Precedent:** searches past recall and service-bulletin PDFs page by page (ColQwen2).
   - **Skeptic:** tries to explain the signal away (a media spike, a change in which model years are on the road).
   - **Brief writer:** writes the brief and may cite only items that were retrieved.
5. **Review:** a person approves or rejects each brief, and the decision is saved as feedback.

## The headline metric

Replay history with a strict **as-of date**, so the system can never see data from after that date, and ask:
*did EarlyRecall flag the defect before the recall was issued, and by how many weeks?*
The NHTSA recall database is the answer key, so nothing has to be hand-labeled for this metric.

## Data sources

All free public APIs, no scraping.

| Source | Use |
|---|---|
| NHTSA Complaints API + flat-file history | Main complaint stream. Its `components` field gives free classification labels |
| NHTSA Recalls API + recall/TSB PDFs | Answer key for the backtest, and documents for the precedent search |
| openFDA (device/drug adverse events, enforcement) | Second domain, to show the design isn't tied to vehicles |
| CPSC SaferProducts API | Consumer products, including complaint photos |

## Stack

| Layer | Choice |
|---|---|
| Storage / retrieval | Postgres 16 + pgvector + `tsvector` (keyword search) |
| Encoders | ModernBERT (fine-tuned classifier), GLiNER (NER), bge-m3 (embeddings), bge-reranker-v2 |
| Forecasting | Chronos-Bolt vs a seasonal baseline |
| Document retrieval | ColQwen2 (recall PDFs as page images) |
| LLMs | Qwen3-32B (AWQ) / Qwen3-8B on vLLM. Judge from a different model family |
| Agents | LangGraph |
| Observability | Langfuse (traces, prompt versions, GPU-seconds per run), MLflow |
| API / UI | FastAPI + React dashboard |

## Quickstart

```bash
uv sync                          # core deps
uv sync --extra ml --extra agents --extra observability   # everything
uv run pytest
uv run earlyrecall               # prints the version
```

Coming in weeks 1–2: `docker compose up -d` (Postgres + pgvector), `earlyrecall ingest`, and database migrations.

## Evaluation

No results yet. Every number in this table will be measured, never estimated.

| Layer | Metric | Ground truth | Result |
|---|---|---|---|
| Signal detection (backtest 2019–2024) | Recall@N, median lead time (weeks), false alarms per week | NHTSA recall database | — |
| Classification | Macro-F1 and cost per 1k complaints: fine-tuned vs zero-shot vs LLM | NHTSA `components` | — |
| NER | Span F1 | ~300 hand-labeled complaints | — |
| Retrieval | nDCG@10, Recall@20, with and without reranker / ColQwen2 | Recall-to-complaint links | — |
| Brief quality | Citation precision, faithfulness (judge vs humans, Cohen's κ) | ~50 human labels | — |
| Agents | False alarms with and without the skeptic agent | Backtest | — |
| Ops | p95 latency and $ per brief | Langfuse | — |

CI will fail a pull request if backtest recall or citation precision drops by more than 2 points against `main`.

## Design decisions

- **As-of isolation:** every query takes an `as_of` date, so the backtest cannot see future data. This is the hardest engineering in the project.
- **Skeptic agent:** exists to cut false alarms, and an ablation in the eval measures whether it does.
- **Model routing by cost:** cheap fine-tuned encoders handle the per-complaint work. LLMs run only on the few flagged signals.
- **pgvector instead of a vector DB service:** enough at this scale, and one less system to run.
- **Open-weight only:** runs on one GPU with no vendor lock-in, and cost per brief is measured.

## Roadmap

- [ ] Weeks 1–2: NHTSA ingestion (complaints + recalls), schema, as-of query layer, pgvector
- [ ] Weeks 3–4: enrichment: classifier baseline and fine-tune, GLiNER, embeddings, clustering
- [ ] Weeks 5–6: Chronos forecasting, anomaly scoring, **backtest harness (first headline number)**
- [ ] Weeks 7–8: LangGraph investigation graph, hybrid retrieval + reranker, ColQwen2 over recall PDFs
- [ ] Week 9: brief writer with citations, human review queue, Langfuse
- [ ] Week 10: full eval suite, judge calibration, CI gate, skeptic ablation
- [ ] Week 11: openFDA as a second domain, CPSC image path (optional)
- [ ] Week 12: dashboard, deploy, demo video, blog post on the backtest

## License

MIT
