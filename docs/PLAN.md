# Project proposal: **EarlyRecall** — a multi-agent system that finds product-safety defects before the official recall

## Context
You want one portfolio project that gets you hired as an AI engineer in 2026. Your folder already has `regrag` (RAG over regulations with citations), `homeops` (LangGraph agents, receipt OCR, LLM usage logging) and `ron` (a small GPT trained from scratch). A fourth "chat with your PDFs" project adds nothing. The gaps are **signal detection on live data**, **time-series and ML pipelines next to LLMs**, and **an evaluation you can defend with a number from the real world**. EarlyRecall fills those three gaps.

## What it does
EarlyRecall pulls in consumer safety complaints from public government APIs every day. It groups complaints that describe the same failure, for example "2023 SUV X, brake pedal goes to floor, ABS module". It forecasts how many complaints each group should get, and flags groups that are growing faster than the forecast. A team of agents then investigates each flagged group and writes a **cited safety-signal brief**, the kind of document an automaker's or manufacturer's safety team or a regulator's analyst writes today by hand.

**Real problem:** NHTSA, FDA and CPSC receive hundreds of thousands of complaints a year. Recalls often come months after the complaints first start to cluster. Spotting those clusters early is a real, funded job in pharmacovigilance, automotive and consumer-product safety.

**Constraint: every model is open-weight and self-hosted.** No closed LLM APIs. This becomes a selling point: "runs on one GPU, no vendor lock-in, $X per brief."

**The main metric, which few portfolio projects have:** replay history with a strict as-of date and check *"did EarlyRecall flag the defect before the government issued the recall, and by how many weeks?"* The real recall database is the answer key, so you don't need to hand-label anything.

## Real data APIs (all free, no scraping)
| Source | Use |
|---|---|
| NHTSA Complaints API + flat-file history (vehicles, since the 1990s) | Main complaint stream. Its `components` field gives free labels for classification |
| NHTSA Recalls API + recall/TSB PDFs | Answer key for the backtest, plus documents for retrieval |
| openFDA (device/drug adverse events, enforcement reports) | Second domain, which shows the design isn't tied to vehicles |
| CPSC SaferProducts API (includes some photos) | Consumer products and the image tasks |

## HuggingFace tasks used (from your screenshot)
| Task | Where it is used | Model to start with |
|---|---|---|
| **Token Classification** | Pull out component, failure mode, injury and conditions from each complaint | GLiNER (zero-shot NER), later fine-tuned |
| **Text Classification** / **Zero-Shot Classification** | Route each complaint to a component and severity. Compare fine-tuned vs zero-shot vs LLM on cost and accuracy | ModernBERT fine-tune vs bart-mnli vs Qwen3-8B (prompted) |
| **Feature Extraction** + **Sentence Similarity** | Embed complaints and cluster them into candidate defects (HDBSCAN) | bge-m3 |
| **Time Series Forecasting** | Forecast expected complaint volume per cluster. A large positive gap from the forecast becomes a signal | Chronos-Bolt (zero-shot) vs a seasonal baseline |
| **Text Ranking** | Rerank evidence before the agents read it | bge-reranker-v2 |
| **Visual Document Retrieval** | Search recall PDFs and service bulletins (scanned pages, tables, diagrams) page by page as images | ColQwen2 |
| **Image-Text-to-Text** / **Zero-Shot Object Detection** | Read CPSC complaint photos ("melted charger port") and add the result to the evidence | Qwen2.5-VL / OWLv2 |
| **Summarization** / **Text Generation** | Write the cited signal brief | Qwen3-32B (or gpt-oss-20b) via vLLM |

## System design
```
 ingest (cron/Prefect) ─► Postgres + pgvector ─► enrich workers (NER, classify, embed)
                                │
                     cluster + forecast job (daily)
                                │  anomaly score > threshold
                                ▼
            LangGraph investigation graph (one run per signal)
   ┌──────────────┬────────────────────┬─────────────────────┐
   Triage agent   Evidence agent       Precedent agent       Skeptic agent
   (is it real?   (hybrid search +     (ColQwen2 over past   (tries to explain
    dedupe)        rerank complaints)   recalls/TSBs)         it away: media
                                                              spike, model-year mix)
                                └───────────► Brief writer (only cites retrieved items)
                                                   │
                                     human review queue (approve/reject → feedback rows)
```
Design choices that show in an interview:
- **The skeptic agent** is there to cut false alarms, and the eval measures how much it helps (ablation).
- **As-of-date isolation:** every query takes `as_of`, so the backtest cannot see future data. That data leakage guard is the hardest engineering in the project and is worth a blog post.
- **Model routing by cost:** cheap fine-tuned encoders handle the high-volume per-complaint work. LLMs run only on the few flagged signals. Log GPU-seconds and $ per signal.
- **Self-hosted serving:** one GPU box runs vLLM (LLM), TEI (embeddings + reranker) and the vision models. Measure throughput and quantization quality loss (AWQ vs FP16 on the eval set) for one more interview story.
- **Idempotent ingestion** with watermarks, plus retries on API rate limits.

## Tech stack
- **Orchestration:** LangGraph (you already use it in `homeops`, so the patterns carry over)
- **Storage/retrieval:** Postgres 16 + **pgvector** (+ `tsvector` for hybrid BM25). Pinecone is not needed and pgvector is enough at this scale. Say so in the README.
- **Models:** HF `transformers`/`sentence-transformers`, GLiNER, Chronos via `chronos-forecasting`, ColQwen2 via `colpali-engine`. Serve on HF Inference Endpoints or a single GPU box (Modal or RunPod).
- **LLMs (open-weight only):** served by **vLLM** behind its OpenAI-compatible API, with guided decoding (JSON schema) for structured output.
  - Agents and brief writer: Qwen3-32B (AWQ 4-bit fits one 48GB GPU), or gpt-oss-20b as a lighter option
  - Cheap router and classifier baseline: Qwen3-8B
  - Judge: **a different model family** from the writer (e.g. Llama-3.3-70B or Mistral-Small-3) to avoid a model grading its own style. Calibrate against human labels anyway.
- **LLMOps:** Langfuse, self-hosted (traces, prompt versions, GPU-seconds per run), MLflow for the fine-tuned models, eval gate in GitHub Actions (CI runs evals against a small model, e.g. Qwen3-8B, on a cached test set to stay cheap)
- **API/UI:** FastAPI plus a React signal dashboard. Reuse `regrag/web` components (`CitationCard`, `PassageList`, `DocBadge`).
- **Infra:** Docker Compose for local, one-command deploy (Fly.io or Railway). Prefect or plain cron for jobs.

### Reuse from your existing code
- `homeops/src/homeops/llm/`: `structured_call`, `UsageLoggingHandler`, `get_chat_model`, i.e. structured output and token/cost logging. Point it at the vLLM base URL, since vLLM speaks the OpenAI API (`homeops/evals/benchmarks/native_base_url` already shows the pattern).
- `homeops/src/homeops/graph/`: LangGraph state and routing pattern (`HouseholdState`, `Route`)
- `homeops/evals/benchmarks/`: `load_cases`, `run_case`, `score`, `judge_plan` as the starting point for the eval harness
- `regrag/web/src/components/`: citation UI

## Eval harness (the part that gets you hired)
| Layer | Metric | Ground truth |
|---|---|---|
| Signal detection (backtest 2019–2024) | Recall@N of real recalls, **median lead time in weeks**, false alarms per week | NHTSA recall database |
| Classification | Macro-F1, cost per 1k complaints: fine-tuned vs zero-shot vs LLM | NHTSA `components` field |
| NER | Span F1 | ~300 hand-labeled complaints |
| Retrieval | nDCG@10, Recall@20, with and without reranker and ColQwen2 | Recall-to-complaint links |
| Brief quality | Citation precision, faithfulness (LLM judge **checked against ~50 human labels, report Cohen's κ**) | Human subset |
| Agents | Ablation: with and without the skeptic agent, effect on false alarms | Backtest |
| Ops | p95 latency and $ per signal brief | Langfuse |

CI: a pull request fails if backtest recall or citation precision drops by more than 2 points against `main`.

## Mapping to 2026 AI engineering job descriptions
| Common JD line | Evidence in EarlyRecall |
|---|---|
| "Build RAG systems in production" | Hybrid + visual doc retrieval, reranking, measured nDCG |
| "Multi-agent / agentic workflows" | LangGraph graph with 5 roles, skeptic ablation |
| "LLM evaluation frameworks" | Layered evals, judge calibrated with κ, CI gate |
| "LLMOps / observability" | Langfuse traces, prompt versioning, cost per run |
| "Fine-tune and serve models" | ModernBERT classifier, GLiNER fine-tune, GPU serving |
| "Cost/latency tradeoffs" | Encoder vs LLM cost table, model routing |
| "Work with messy real-world data" | 4 government APIs, dedupe, as-of isolation |
| "ML beyond LLMs" | Time-series forecasting, clustering, anomaly detection |

## Resume bullets (template: fill in with your real measured numbers, never estimates)
- Built EarlyRecall, a multi-agent safety-signal system over **[N]M** NHTSA/FDA/CPSC complaints. In a leakage-free 5-year backtest it flagged **[X]%** of recalls a median of **[W] weeks** before they were issued.
- Cut false alarms by **[Y]%** with an adversarial "skeptic" agent, confirmed by ablation.
- Replaced per-complaint LLM calls with a fine-tuned ModernBERT classifier (**[F1]** macro-F1, **[Z]×** cheaper per 1k complaints).
- Built a CI eval gate (retrieval nDCG, citation precision, judge κ=**[k]** against human labels) that blocks regressions on every PR.

## 12-week plan
1. **Weeks 1–2:** Ingestion for NHTSA (complaints + recalls), schema, as-of query layer, pgvector
2. **Weeks 3–4:** Enrichment: classifier baseline then fine-tune, GLiNER, embeddings, clustering
3. **Weeks 5–6:** Chronos forecasting + anomaly scoring, **backtest harness (first headline number)**
4. **Weeks 7–8:** LangGraph investigation graph, hybrid retrieval + reranker, ColQwen2 over recall PDFs
5. **Week 9:** Brief writer with citations, human review queue, Langfuse
6. **Week 10:** Full eval suite, judge calibration, CI gate, skeptic ablation
7. **Week 11:** openFDA as second domain, plus the CPSC image path (optional, cut it first if time runs short)
8. **Week 12:** Dashboard, deploy, README with architecture and eval tables, 3-minute demo video, blog post on the backtest

## Verification (how you know it's done)
- `docker compose up` followed by one command runs ingestion, enrichment and a backtest from scratch
- The backtest report shows recall and lead time for a fixed list of known recalls (e.g. well-documented airbag, brake and fuel-pump recalls)
- The eval CI job fails on purpose when a deliberately worse prompt is committed
- The live demo shows a signal with its brief, and every claim links to a complaint or recall page

## Out of scope
Audio tasks (ASR/TTS), Text-to-Image/Video/3D, RL/robotics. They don't fit this problem, and adding them would look like ticking boxes.
