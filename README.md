# Clinical Protocol RAG & LLMOps Pipeline

Live Demo: https://clinical-rag-llmops-loch9asdtdahajyokch8zk.streamlit.app

After building my [Sepsis Early Warning System](https://github.com) to flag high-risk ICU patients from vitals and lab data, I wanted to build the next step in that workflow: a quick way to look up the exact treatment protocol once an alert fires.

In critical care, a chatbot that guesses drug dosages or timing windows is worse than useless. Instead of relying on generic LLM outputs, I built a local-first RAG service grounded strictly in ICU sepsis guidelines—complete with source citations, similarity thresholds, and automated evaluation in MLflow.

## How It Works

* **Local Retrieval (No API Keys Required):** Protocols are chunked and indexed into Qdrant using `BAAI/bge-small-en-v1.5` embeddings on CPU. If an `OPENAI_API_KEY` is provided, `gpt-4o-mini` synthesizes the answer; otherwise, the app falls back to extractive retrieval out of the box.
* **Citations & 0.80 Confidence Threshold:** Every answer shows the exact source file and cosine similarity score. Any match below `0.80` triggers a warning so the user checks the secondary source instead of trusting the top result blindly.
* **Evaluation in MLflow:** `src/evaluate.py` runs a benchmark question set and logs **Retrieval Recall@2 (100.0%)** and **Answer Faithfulness (74.2%)** to a local SQLite database. Looking at those runs showed that longer protocols (like the Hour-1 Bundle) sometimes rank second behind shorter chunks—making a cross-encoder re-ranker and out-of-scope abstention tracking the clear next steps.

## Architecture

1. **Ingestion (`src/ingest.py`):** Splits plain-text ICU protocols into overlapping chunks, encodes them with `BAAI/bge-small-en-v1.5`, and stores the vectors with source metadata in Qdrant.
2. **Retrieval & Generation (`src/rag_engine.py`):** Queries Qdrant via cosine similarity and generates responses using `gpt-4o-mini` (`temperature=0.0`) or extractive fallback mode.
3. **Evaluation (`src/evaluate.py`):** Evaluates retrieval and faithfulness against a benchmark question set and logs parameters and metrics to MLflow.
4. **API & UI (`src/api.py`, `app/streamlit_app.py`):** Exposes `/health` and `/ask` endpoints via FastAPI alongside a Streamlit interface for live queries and benchmark runs.

## Tech Stack

* **Vector Store:** Qdrant (local persistent storage)
* **Embeddings:** `BAAI/bge-small-en-v1.5` (`sentence-transformers`)
* **Generation:** OpenAI API (`gpt-4o-mini`) with extractive fallback
* **Backend & UI:** FastAPI, Pydantic, Streamlit
* **LLMOps & Quality:** MLflow (SQLite backend), Pytest, Ruff, GitHub Actions, Docker Compose

## Project Structure

```text
clinical-rag-llmops/
├── .github/workflows/ci.yml   # Automated linting and tests on push
├── app/streamlit_app.py       # Interactive UI for querying protocols and running evals
├── data/protocols/            # Source clinical text guidelines
├── src/
│   ├── api.py                 # FastAPI endpoints (/health, /ask)
│   ├── config.py              # Pydantic settings and paths
│   ├── evaluate.py            # Benchmark script logging metrics to MLflow
│   ├── ingest.py              # Document chunking and Qdrant vector indexing
│   └── rag_engine.py          # Core retrieval and grounded generation logic
├── tests/test_rag.py          # API and evaluation threshold tests
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── requirements.txt
```

## Local Setup

Clone the repository and set up a Python 3.12 virtual environment:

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

### Example API Request

Once FastAPI is running, query the `/ask` endpoint:

```bash
curl -X POST "http://127.0.0" \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the key interventions in the Sepsis Hour-1 Bundle?"}'
```

Example response:

```json
{
  "question": "What are the key interventions in the Sepsis Hour-1 Bundle?",
  "answer": "Measure lactate level, obtain blood cultures prior to administering antibiotics, administer broad-spectrum antibiotics, begin rapid administration of 30 mL/kg crystalloid for hypotension or lactate >= 4 mmol/L, and apply vasopressors if hypotensive during or after fluid resuscitation.",
  "sources": [
    {
      "text": "Hour-1 Bundle: Measure lactate level...",
      "source": "sepsis_hour_1_bundle.txt",
      "score": 0.864
    }
  ]
}
```

## MLflow Experiment Tracking

Evaluation runs, parameters, and metrics are stored locally in `mlruns.db`. To inspect and compare runs in the MLflow UI:

```bash
mlflow ui --backend-store-uri sqlite:///mlruns.db
```

Once running, open `http://127.0.0.1:5000` in your browser.

## Testing & Docker

Run linting and tests locally (the same checks run automatically on push via GitHub Actions):

```bash
ruff check src tests app
pytest -v
```

Or build and start both the API and Streamlit containers using Docker Compose:

```bash
docker compose up --build
```

* FastAPI Docs: `http://localhost:8000/docs`
* Streamlit UI: `http://localhost:8501`

