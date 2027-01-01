# Clinical Protocol RAG & LLMOps

Live Demo: https://clinical-rag-llmops-loch9asdtdahajyokch8zk.streamlit.app

After building my [Sepsis Early Warning System](https://github.com) to flag high-risk ICU patients from vitals and labs, I built the next piece of that workflow: fast lookup of the right treatment protocol once an alert fires.

In the ICU, guessing drug dosages or timing windows is worse than having no answer. Instead of relying on raw LLM outputs, this service runs local-first retrieval grounded strictly in sepsis guidelines, with source citations, a confidence cutoff, and threshold sweeps tracked in MLflow.

## How It Works

* **Local Retrieval:** Protocols are chunked and stored in Qdrant using CPU embeddings (`BAAI/bge-small-en-v1.5`). No API key is needed out of the box—if `OPENAI_API_KEY` is set, `gpt-4o-mini` writes the answer; otherwise it falls back to extractive chunks.
* **Citations & 0.80 Cutoff:** Every response shows the source file and cosine similarity score. Queries scoring below `0.80` are rejected as out of scope so the system refuses to guess when a protocol isn't covered.
* **MLflow Evaluation:** `src/evaluate.py` runs a 7-question benchmark (4 sepsis protocol questions + 3 out-of-scope drug dosage questions) across thresholds `0.70` to `0.85` and logs runs to SQLite. Between `0.70` and `0.80`, out-of-scope abstention holds at **100%** with **0% false refusals** (**100% Recall@2**, **75.1% faithfulness**); pushing to `0.85` causes false refusals to jump to **75%**.

## Architecture

1. **Ingestion (`src/ingest.py`):** Splits plain-text guidelines into overlapping chunks, embeds them with `BAAI/bge-small-en-v1.5`, and saves vectors plus metadata in Qdrant.
2. **RAG Engine (`src/rag_engine.py`):** Searches Qdrant by cosine similarity, enforces the `0.80` abstention cutoff, and answers via `gpt-4o-mini` (`temperature=0.0`) or extractive fallback.
3. **Evaluation (`src/evaluate.py`):** Runs the threshold sweep and logs `recall_at_k`, `avg_faithfulness`, `abstention_rate`, and `false_refusal_rate` to MLflow.
4. **API & UI (`src/api.py`, `app/streamlit_app.py`):** Exposes `/health` and `/ask` in FastAPI alongside a Streamlit app for querying protocols and running evals.

## Stack

* **Retrieval:** Qdrant (local storage), `BAAI/bge-small-en-v1.5` (`sentence-transformers`)
* **Generation:** OpenAI API (`gpt-4o-mini`) + extractive fallback
* **App:** FastAPI, Pydantic, Streamlit
* **Ops & Testing:** MLflow (SQLite), Pytest, Ruff, GitHub Actions, Docker Compose

## Layout

```text
clinical-rag-llmops/
├── .github/workflows/ci.yml   # Linting and tests on push
├── app/streamlit_app.py       # UI for queries and threshold sweeps
├── data/protocols/            # ICU protocol text files
├── src/
│   ├── api.py                 # FastAPI routes (/health, /ask)
│   ├── config.py              # Settings and paths
│   ├── evaluate.py            # Benchmark and MLflow logging
│   ├── ingest.py              # Chunking and Qdrant indexing
│   └── rag_engine.py          # Retrieval, cutoff check, and generation
├── tests/test_rag.py          # API and metric threshold tests
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── requirements.txt
```

## Setup & Run

```bash
git clone https://github.com/BataSocko/clinical-rag-llmops.git
cd clinical-rag-llmops
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m src.ingest
python -m src.evaluate

uvicorn src.api:app --reload
# or
streamlit run app/streamlit_app.py
```

### API Example

```bash
curl -X POST "http://127.0.0" \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the key interventions in the Sepsis Hour-1 Bundle?"}'
```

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

## MLflow Tracking

Runs are saved locally in `mlruns.db`. To compare thresholds in the UI:

```bash
mlflow ui --backend-store-uri sqlite:///mlruns.db
```

Open `http://127.0.0.1:5000` in your browser.

## Tests & Docker

```bash
ruff check src tests app
pytest -v
```

Or run both services via Docker Compose:

```bash
docker compose up --build
```

* FastAPI Docs: `http://localhost:8000/docs`
* Streamlit UI: `http://localhost:8501`


