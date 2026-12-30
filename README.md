# Clinical Protocol RAG & LLMOps Pipeline

**Live Demo:** [clinical-rag-llmops.streamlit.app](https://clinical-rag-llmops-loch9asdtdahajyokch8zk.streamlit.app)

A retrieval-augmented generation (RAG) service for querying ICU sepsis and critical care protocols, paired with automated retrieval and faithfulness evaluation in MLflow.

## Problem & Approach

In clinical workflows, ungrounded LLM responses are unusable if they fabricate drug dosages or intervention thresholds. This repository implements a local-first RAG pipeline that indexes critical care protocols into Qdrant, retrieves relevant chunks using dense embeddings, and returns answers tied strictly to source files.

To keep the service reproducible without external API dependencies, embeddings run locally on CPU with `BAAI/bge-small-en-v1.5`, and answer generation falls back to extractive retrieval when `OPENAI_API_KEY` is not configured.

## System Architecture

1. **Ingestion (`src/ingest.py`):** Splits plain-text ICU protocols into overlapping chunks, encodes them with `BAAI/bge-small-en-v1.5`, and persists vectors with source metadata in Qdrant.
2. **Retrieval & Generation (`src/rag_engine.py`):** Queries Qdrant via cosine similarity and generates responses using `gpt-4o-mini` (`temperature=0.0`) or extractive fallback mode.
3. **Evaluation (`src/evaluate.py`):** Runs a benchmark question set, computes `Recall@K` and token-overlap `Faithfulness`, and logs parameters and metrics to MLflow (SQLite backend).
4. **Serving (`src/api.py` & `app/streamlit_app.py`):** Exposes `/health` and `/ask` endpoints via FastAPI alongside a Streamlit interface for live queries and benchmark runs.

## Tech Stack

- **Vector Store:** Qdrant (local persistent storage)
- **Embeddings:** `BAAI/bge-small-en-v1.5` via `sentence-transformers`
- **Generation:** OpenAI API (`gpt-4o-mini`) with extractive fallback
- **API & UI:** FastAPI, Pydantic, Streamlit
- **Experiment Tracking:** MLflow (SQLite backend)
- **Quality & Deployment:** Pytest, Ruff, GitHub Actions, Docker Compose

## Project Structure

```text
clinical-rag-llmops/
├── .github/workflows/ci.yml   # Automated linting and testing on push
├── app/streamlit_app.py       # Interactive UI for querying protocols and running evals
├── data/protocols/            # Source clinical text guidelines
├── src/
│   ├── api.py                 # FastAPI endpoints (/health, /ask)
│   ├── config.py              # Pydantic settings and paths
│   ├── evaluate.py            # Benchmark script logging Recall@K and Faithfulness to MLflow
│   ├── ingest.py              # Document chunking and Qdrant vector indexing
│   └── rag_engine.py          # Core retrieval and grounded generation logic
├── tests/test_rag.py          # API and evaluation threshold tests
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── requirements.txt
```

## Local Setup

Clone the repository and create a Python 3.12 virtual environment:

```bash
git clone https://github.com/BataSocko/clinical-rag-llmops.git
cd clinical-rag-llmops
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Index the clinical protocols and run the evaluation benchmark:

```bash
python -m src.ingest
python -m src.evaluate
```

Start the FastAPI service or the Streamlit app:

```bash
uvicorn src.api:app --reload
# or
streamlit run app/streamlit_app.py
```

## Testing & CI

Run linting and unit/regression tests locally (the same checks run automatically on push via GitHub Actions):

```bash
ruff check src tests app
pytest -v
```

## Docker Deployment

Build and start both the API and Streamlit containers:

```bash
docker compose up --build
```

- **FastAPI Docs:** `http://localhost:8000/docs`
- **Streamlit UI:** `http://localhost:8501`

