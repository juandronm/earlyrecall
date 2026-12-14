# EarlyRecall

Find product-safety defects in public complaint data **before** the official recall.
EarlyRecall reads consumer safety complaints from government APIs every day, spots groups of complaints that are growing
faster than expected, and has a team of agents write a **cited safety-signal brief** for each one.
Every model is **open-weight and self-hosted**, with no closed LLM APIs.

> Status: Phases 1–3 are done. NHTSA complaints and recalls load into Postgres daily through a leakage-safe as-of layer, every complaint is labeled, extracted, embedded and clustered, and the 2019–2024 backtest has its first headline number. Next: investigation agents and retrieval (weeks 7–8). Full plan: [docs/PLAN.md](docs/PLAN.md).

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

1. **Ingest:** downloads NHTSA's complaint and recall files every day, adds only rows it has not seen, and retries when rate-limited.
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
uv run earlyrecall               # prints the version

docker compose up -d             # Postgres 16 + pgvector on 127.0.0.1:5433
uv run alembic upgrade head      # create the tables
uv run earlyrecall ingest --backfill   # full NHTSA history (~400 MB download, ~1 min to load)
uv run earlyrecall ingest        # daily: fresh files, adds only new rows
uv run --extra ml earlyrecall embed   # bge-m3 embeddings, only for new complaints (full run ~2.7 h on an RTX 4060, resumable)
uv run --extra ml earlyrecall classify   # component + severity labels: NHTSA's own, ModernBERT only where NHTSA has none (~4%); resumable, ~10 min
uv run --extra ml earlyrecall extract   # GLiNER entities (component, failure mode, injury, driving condition), only for new complaints; resumable
uv run --extra ml earlyrecall cluster   # HDBSCAN candidate defects as of today, with top-terms labels
uv run pytest                    # DB tests skip when Postgres is not running
```

## Evaluation

Every number in this table is measured, never estimated. A dash means not measured yet.

| Layer | Metric | Ground truth | Result |
|---|---|---|---|
| Signal detection (backtest 2019–2024) | Recall@N, median lead time (weeks), false alarms per week, lift over size-matched base rate | NHTSA recall database | Group level, no clustering: 8-week rule per model year lift 1.30 (precision 14.6% vs 11.2%), 8-week rule 1.12, 1-week rule 0.96. Chronos-Bolt as the forecast: 1.18 per group (recall 5.0% vs 3.6%, 30 vs 23 false alarms per week), 1.18 per model year (recall 3.1% vs 2.4%, 44 vs 29). Its raw forecast is biased: 4–6x too low in the sparsest series, too high in most others. Rescaling by series size (fitted on 2015–2018, one-off check) gives 1.14 and 1.03, so no clear gain over the 8-week mean; median lead 26–30 weeks ([report](evals/reports/group_backtest_2019-01-06_2024-12-29.json)). **Cluster backtest (8-week rule per model year, 313 weeks): lift 1.47 over the size-matched base rate (precision 14.7% vs 9.9%), recall 1.4% of reachable recalls (101 of 7,038; 7.1% of ODI-influenced, 29 of 410), median lead 23 weeks, 13.6 false alarms per week. Sanity set: 1 of 12 (GM brake power assist, 34 weeks early)** ([report](evals/reports/backtest_report_2019-01-06_2024-12-29.json)) |
| Classification | Macro-F1 and cost per 1k complaints: fine-tuned vs zero-shot vs LLM | NHTSA `components` | ModernBERT 0.720 at 3.3 GPU-s, Qwen3-8B 0.532 at 721 GPU-s, bart-mnli 0.488 at 223 GPU-s (table below) |
| NER | Span F1 (exact match) | 300 hand-labeled complaints | GLiNER-medium zero-shot 0.387 (P 0.756, R 0.260) at 15.0 GPU-s; component 0.573, failure mode 0.039, injury 0.424, driving condition 0.120 |
| Retrieval | nDCG@10, Recall@20, with and without reranker / ColQwen2 | Recall-to-complaint links | — |
| Brief quality | Citation precision, faithfulness (judge vs humans, Cohen's κ) | ~50 human labels | — |
| Agents | False alarms with and without the skeptic agent | Backtest | — |
| Ops | p95 latency and $ per brief | Langfuse | — |

### Classifier cost table

Measured on the same 2,000 complaints from 2023–2024 (`evals/data/classify_test.jsonl`), on one local GPU. ModernBERT was trained only on 2017–2021 and validated on 2022, so the test years were never seen in training. Reproduce with `uv run python -m evals.classify_baseline --model <bart|qwen|modernbert>`.

| Model | Macro-F1 | Micro-F1 | Hit rate | GPU-s / 1k complaints |
|---|---|---|---|---|
| bart-large-mnli (zero-shot, top-1) | 0.488 | 0.498 | 0.587 | 222.7 |
| Qwen3-8B (prompted, 1–3 labels) | 0.532 | 0.525 | 0.830 | 721.3 |
| **ModernBERT-base (fine-tuned, multi-label)** | **0.720** | **0.757** | **0.883** | **3.3** |

The scores cover component labels only. Macro-F1 leaves out labels with fewer than 20 test examples. Hit rate is the share of complaints where at least one predicted label is correct.

CI will fail a pull request if backtest recall or citation precision drops by more than 2 points against `main`.

## Design decisions

- **As-of isolation:** every query takes an `as_of` date, so the backtest cannot see future data. This is the hardest engineering in the project.
- **Skeptic agent:** exists to cut false alarms, and an ablation in the eval measures whether it does.
- **Model routing by cost:** cheap fine-tuned encoders handle the per-complaint work. LLMs run only on the few flagged signals.
- **pgvector instead of a vector DB service:** enough at this scale, and one less system to run.
- **Open-weight only:** runs on one GPU with no vendor lock-in, and cost per brief is measured.

## Roadmap

Each phase ends with a **Done when** check. A phase is finished only when that check passes, not when the code is written.

### Weeks 1–2: data foundation (NHTSA ingestion, schema, as-of layer)

- [x] `docker-compose.yml` with Postgres 16 + pgvector, and `.env.example` with `EARLYRECALL_*` settings (pydantic-settings)
- [x] Alembic migrations for the core tables:
  - `complaints`: NHTSA id, make / model / model year, component, free-text description, failure date, **date NHTSA received it**, crash / fire / injury / death flags
  - `recalls`: campaign number, affected vehicles, component, summary, **report date**
  - `ingest_runs`: source, watermark, rows added, status (so every load can be audited)
- [x] One-time history backfill from the NHTSA flat files (complaints, and recalls from the pre- and post-2010 files), loaded with `COPY` for speed
- [x] Daily ingest that re-downloads the flat files (the complaints API cannot list complaints by date):
  - upsert on the NHTSA id, so re-running the same day adds no duplicates. There is no date filter, so a row NHTSA publishes late can't be skipped. The watermark is kept in `ingest_runs` as a record only
  - retry with backoff on HTTP 429 and 5xx (httpx)
- [x] **As-of query layer** (`earlyrecall.asof`): every read takes `as_of` and filters on the date NHTSA *published* the row (the later of received and added to the file), never the failure date (a complaint can describe a failure from years earlier but only becomes visible once it is filed)
- [x] `earlyrecall ingest --source nhtsa [--backfill]` command
- [x] Tests: the upsert is idempotent, each run is logged as ok with its watermark or as failed, downloads retry, and an `as_of` query never returns a row published after `as_of`

**Done when:** `docker compose up -d && uv run earlyrecall ingest --backfill` loads the full complaint history, a second run adds 0 rows, and the leakage test passes.

**Result (2026-11-15):** 2,266,695 complaints and 329,906 recalls loaded. A second run adds 0 rows, and the leakage tests pass. A daily run takes about 80 s, including the downloads.

### Weeks 3–4: enrichment (classify, extract, embed, cluster)

- [x] **Classification baseline:** zero-shot (bart-mnli) and a prompted Qwen3-8B, scored against the NHTSA `components` field as labels
- [x] **Fine-tuned ModernBERT** component + severity classifier. Time-based split (train on older years, test on newer), tracked in MLflow. Components are scored on the test set; severity is not scored there yet
- [x] Cost table: macro-F1 and $ / GPU-seconds per 1k complaints for zero-shot vs fine-tuned vs LLM
- [x] **GLiNER** extraction of component, failure mode, injury and conditions (speed, weather). Hand-label ~300 complaints for span F1 (`evals/ner_eval.py --draft` writes model output to correct by hand)
- [x] **bge-m3 embeddings** stored in pgvector, plus a `tsvector` column for keyword search
- [x] **Clustering:** HDBSCAN over embeddings within each make / model / component group, so each cluster is a candidate defect. Each cluster gets a short label made from its top terms
- [x] Enrichment runs as a batch job that only processes new rows

**Done when:** every complaint has a component label, extracted entities and an embedding, and the classifier cost table is filled in with measured numbers.

### Weeks 5–6: forecasting, anomaly scoring, backtest (first headline number)

- [x] Weekly complaint counts per cluster, built from the as-of layer
- [x] **Forecast** each cluster's expected volume: a seasonal-naive baseline first, then Chronos-Bolt (zero-shot)
- [x] **Anomaly score:** how far the complaints of the last 8 weeks are above the forecast's upper quantile (a negative binomial, since complaint counts vary more than Poisson), with at least 5 complaints, so a jump from 2 to 4 complaints doesn't count as a signal. Score above the threshold → signal. A one-week spike test was tried first and was no better than chance: complaints build up over months
- [x] **Backtest harness:** step weekly through 2019–2024. Each week, rebuild clusters and forecasts using only data up to that week, and record the signals
- [x] **Match signals to recalls:** the same make / model / model year and component, with the signal raised before the recall's report date
- [x] Report: recall@N, median lead time in weeks, false alarms per week, and Chronos vs baseline. Each against a **size-matched base rate**: busy groups get more recalls, so a signal only counts as skill if it beats candidates of the same volume (lift > 1)
- [x] `evals/group_backtest.py`: the same scoring on whole make/model/component groups, without clustering, to try detectors in minutes
- [x] A fixed list of 12 large, well-documented recalls (airbags, brakes, fuel pumps) as a sanity set, reported one by one (`KNOWN_RECALLS` in `backtest.py`)

**Done when:** `uv run earlyrecall backtest` writes a report to `evals/reports/` with the headline numbers, and those numbers go into the Evaluation table.

### Weeks 7–8: investigation agents and retrieval

- [ ] vLLM serving Qwen3-32B (AWQ) behind its OpenAI-compatible API, with JSON-schema guided decoding for structured outputs
- [ ] **Hybrid retrieval** over complaints (`tsvector` keyword + pgvector, merged with reciprocal rank fusion), then bge-reranker-v2
- [ ] Download recall and service-bulletin PDFs and index them page by page with **ColQwen2**
- [ ] Retrieval eval: nDCG@10 and Recall@20, with and without the reranker and ColQwen2, using recall-to-complaint links as labels
- [ ] **LangGraph graph**, one run per signal:
  - **Triage:** is the signal real, and is it a duplicate of an open one?
  - **Evidence:** pull the most relevant complaints for the cluster
  - **Precedent:** find similar past recalls and bulletins
  - **Skeptic:** look for innocent explanations (a news story that set off a wave of filings, a change in which model years are on the road, a change in how NHTSA labels the component)
- [ ] Every agent call stays inside the signal's `as_of` date

**Done when:** one signal from the backtest runs through the whole graph and returns structured outputs from all four agents.

### Week 9: brief writer, review queue, observability

- [ ] **Brief writer:** a fixed brief layout (summary, affected vehicles, evidence, precedent, the skeptic's counter-arguments, confidence)
- [ ] Citations enforced: every claim must cite a retrieved complaint or recall id, and a brief that cites anything else is rejected and regenerated
- [ ] **Human review queue:** approve or reject with a reason, saved as feedback rows for later evals
- [ ] **Langfuse** self-hosted: traces for each graph run, prompt versions, GPU-seconds and $ per brief

**Done when:** a flagged signal produces a brief in which every citation resolves to a real complaint or recall, and its full trace is visible in Langfuse.

### Week 10: full eval suite and CI gate

- [ ] Hand-label ~50 briefs for citation precision and faithfulness
- [ ] **LLM judge** from a different model family than the writer, checked against those labels (report Cohen's κ)
- [ ] **Skeptic ablation:** the backtest with and without the skeptic agent, comparing false alarms per week and recall
- [ ] Ops numbers from Langfuse: p95 latency and $ per brief
- [ ] **GitHub Actions eval gate:** runs against Qwen3-8B on a cached test set, and fails the PR if backtest recall or citation precision drops by more than 2 points against `main`

**Done when:** every row in the Evaluation table has a measured number, and a deliberately worse prompt makes CI fail.

### Week 11: second domain (optional, cut first if time runs short)

- [ ] **openFDA** device and drug adverse events through the same ingest → enrich → signal pipeline, with enforcement reports as the answer key
- [ ] **CPSC** SaferProducts complaints, with photos read by Qwen2.5-VL / OWLv2 and added to the evidence

**Done when:** the backtest runs on openFDA data without changes to the pipeline code, only a new source adapter.

### Week 12: ship

- [ ] React signal dashboard over FastAPI: list of signals, the brief, and clickable citations (reusing the citation components from `regrag/web`)
- [ ] One-command deploy (Fly.io or Railway) with the GPU models on Modal or RunPod
- [ ] README: architecture, final eval tables, cost per brief
- [ ] 3-minute demo video, and a blog post on the leakage-free backtest

**Done when:** a live URL shows a real signal with its brief, and every claim on the page links to a complaint or recall.

## License

MIT
