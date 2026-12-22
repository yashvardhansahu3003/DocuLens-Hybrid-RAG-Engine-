# DocuLens Hybrid RAG Engine

**Live Dashboard:** [https://doculens.dihh.in](https://doculens.dihh.in) · **Repository:** [GitHub](https://github.com/yashvardhansahu3003/DocuLens-Hybrid-RAG-Engine-)

**DocuLens** is a hybrid Retrieval-Augmented Generation (RAG) engine for multi-page technical PDFs. It combines **FAISS dense vector search** (`BAAI/bge-small-en-v1.5`) with **BM25 lexical scoring** (`rank-bm25` with a technical symbol tokenizer), merges candidates via **Reciprocal Rank Fusion (RRF)**, resolves multi-turn context via **conversation-aware query rewriting**, reranks passages with a **cross-encoder** (`cross-encoder/ms-marco-MiniLM-L-6-v2`), and enforces **inline chunk-level citations** (`[C1]`, `[C2]`) audited post-generation to limit LLM hallucination.

---

## Evaluation Highlights & Visuals

Evaluated on the bundled 25-page [meridian_v4_architecture_manual.pdf](data/raw/meridian_v4_architecture_manual.pdf) (44 chunks) across [50 benchmark questions](eval/benchmark_questions.json) (25 single-turn architecture/identifier queries + 25 multi-turn follow-ups), reproducible with `python scripts/run_benchmark.py` and `python scripts/export_visuals.py`:

| Metric | Single-Turn Dense Baseline | DocuLens Hybrid RAG | Delta |
|---|---:|---:|---:|
| **25-Page PDF End-to-End Indexing** | — | **0.29 s** (44 chunks) | `< 1 s` |
| **Page Recall@K** | 84.0% (`K=3`) | **100.0%** (`K=5`) | **+16.0 pp** |
| **Grounded Answer Precision** | 76.0% | **98.0%** | **+22.0 pp (+28.95% relative)** |
| **Average Grounding Score** | 1.00 | **1.00** | 100% sentence citation coverage |
| **Average Query Latency** | 6.1 ms | **61.5 ms** | Sub-70 ms end-to-end |

![50-Question Benchmark Comparison](reports/charts/benchmark_comparison.png)

![Grounded Precision by Query Category](reports/charts/category_accuracy.png)

![Indexing Throughput and Query Latency](reports/charts/latency_and_indexing.png)

---

## Architecture

```
                         ┌─────────────────────────────────────┐
                         │        Streamlit Chat & Audit UI     │
                         │  (PDF Upload, Multi-turn Chat, [Ck]) │
                         └──────────────────┬──────────────────┘
                                            │ HTTP / JSON
                         ┌──────────────────▼──────────────────┐
                         │      Asynchronous FastAPI Backend    │
                         │  /ingest (202 Job Queue)  /query     │
                         └─────────┬─────────────────┬─────────┘
                                   │                 │
             ┌─────────────────────▼───┐         ┌───▼─────────────────────────┐
             │   Async PDF Ingestion   │         │     Hybrid Query Pipeline    │
             │ PyMuPDF + NFKC Cleaning │         │ 1. Query Rewriter (Groq /    │
             │ LangChain Text Splitter │         │    Gemini / Local Heuristic) │
             │ FAISS Index + BM25Okapi │         │ 2. FAISS Dense + BM25 RRF    │
             └─────────────┬───────────┘         │ 3. Cross-Encoder Reranker    │
                           │                     │ 4. Grounded Answerer +       │
                           └─────────► Disk ◄────│    Citation Auditor ([Ck])   │
                                   (data/index)  └─────────────────────────────┘
```

---

## Quickstart

### 1. Create Virtual Environment & Install

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools
pip install -e ".[dev]"
```

### 2. Configure API Keys (Optional)

```bash
cp .env.example .env
```

Set `GROQ_API_KEY` or `GEMINI_API_KEY` in `.env` for cloud LLM synthesis (`llama-3.3-70b-versatile` via Groq or `gemini-2.5-flash` via Gemini). Without external keys, DocuLens runs in **local grounded synthesis mode** over the retrieved and reranked chunks.

### 3. Run FastAPI Backend & Streamlit UI

```bash
# Terminal 1 — Async FastAPI backend
PYTHONPATH=src uvicorn doculens.api.main:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2 — Live Streamlit chat & citation audit UI
streamlit run ui/app.py --server.port 8501
```

Open `http://localhost:8501`, click **Load Sample 25-Page Manual** (or upload any PDF), and inspect inline `[C1]`, `[C2]` citations alongside dense/BM25/rerank scores.

### 4. Reproduce Benchmark, Charts & Static Dashboard

```bash
python scripts/run_benchmark.py
python scripts/export_visuals.py
python scripts/export_docs.py
pytest -v
```

### 5. Docker Compose

```bash
docker compose up --build
```

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service health, model names, active LLM provider, document & chunk counts |
| `POST` | `/ingest` | Upload a PDF (`multipart/form-data`); returns `202 Accepted` with `job_id` |
| `POST` | `/ingest/sample` | Queue asynchronous indexing of the bundled 25-page technical manual |
| `GET` | `/ingest/{job_id}` | Poll asynchronous ingestion progress (`queued` -> `processing` -> `completed`) |
| `GET` | `/documents` | List indexed PDFs with page counts, chunk counts, and indexing latency |
| `DELETE` | `/documents/{doc_id}` | Remove a document and rebuild FAISS/BM25 indices |
| `POST` | `/query` | Execute query rewriting, hybrid retrieval, reranking, and citation-audited QA |

---

## Project Structure

```
.
├── data/raw/meridian_v4_architecture_manual.pdf  # 25-page technical reference corpus
├── docs/                                         # GitHub Pages live site (index.html + CNAME)
├── eval/                                         # 50-question benchmark & measured results.json
├── reports/charts/                               # Static matplotlib PNG benchmark visuals
├── scripts/                                      # PDF generator, benchmark, chart & docs exporters
├── src/doculens/                                 # Core RAG engine, ingestion, retrieval & FastAPI
├── tests/                                        # Unit, API, and deliverable verification suite
└── ui/app.py                                     # Streamlit chat & citation audit interface
```
