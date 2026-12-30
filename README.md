# Clinical Protocol RAG & LLMOps Pipeline

An end-to-end Retrieval-Augmented Generation (RAG) system built to query clinical sepsis management protocols with source citations and automated quality evaluation.

## Why I Built This
In clinical environments, standard LLMs cannot be trusted if they hallucinate dosages or treatment steps. I built this project to practice LLMOps fundamentals: indexing medical guidelines into a local vector database, enforcing citation-backed answers, and measuring retrieval quality automatically before deployment.

## Architecture & Tech Stack
* **Vector Database:** Qdrant (local persistent storage)
* **Embeddings:** `BAAI/bge-small-en-v1.5` via `sentence-transformers` (runs locally on CPU)
* **Generation:** OpenAI API (`gpt-4o-mini`) with an extractive fallback mode when no API key is provided
* **API & UI:** FastAPI backend and Streamlit interactive web app
* **Evaluation & Tracking:** Custom `evaluate.py` measuring `Recall@K` and `Faithfulness`, logged to MLflow (SQLite backend)
* **CI/CD & Deployment:** Pytest, Ruff, GitHub Actions, and Docker Compose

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
└── requirements.txt
```

## Quickstart (Local WSL / Linux)

1. **Clone the repository and set up the virtual environment:**
```bash
git clone https://github.com
cd clinical-rag-llmops
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. **Index the protocols and run evaluation:**
```bash
python -m src.ingest
python -m src.evaluate
```

3. **Start the FastAPI service:**
```bash
uvicorn src.api:app --reload
```

4. **Launch the Streamlit UI:**
```bash
streamlit run app/streamlit_app.py
```

## Running with Docker
```bash
docker compose up --build
```
* FastAPI docs: `http://localhost:8000/docs`
* Streamlit UI: `http://localhost:8501`
