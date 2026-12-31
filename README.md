Clinical Protocol RAG & LLMOps Pipeline

Live Demo: clinical-rag-llmops.streamlit.app
A retrieval-augmented generation (RAG) service for querying ICU sepsis and critical care protocols, paired with automated retrieval and faithfulness evaluation in MLflow.

Problem & Approach

In clinical workflows, ungrounded LLM responses are unusable if they fabricate drug dosages or intervention thresholds. This repository implements a local-first RAG pipeline that indexes critical care protocols into Qdrant, retrieves relevant chunks using dense embeddings, and returns answers tied strictly to source files with cosine similarity guardrails.
To keep the service reproducible without external API dependencies, embeddings run locally on CPU with BAAI/bge-small-en-v1.5, and answer generation falls back to extractive retrieval when OPENAI_API_KEY is not configured.

System Architecture

1. Ingestion (src/ingest.py): Splits plain-text ICU protocols into overlapping chunks, encodes them with BAAI/bge-small-en-v1.5, and persists vectors with source metadata in Qdrant.
2. Retrieval & Generation (src/rag_engine.py): Queries Qdrant via cosine similarity, flags matches below a 0.80 confidence threshold, and generates responses using gpt-4o-mini (temperature=0.0) or extractive fallback mode.
3. Evaluation (src/evaluate.py): Runs a benchmark question set, computes Recall@K and token-overlap Faithfulness, and logs parameters and metrics to MLflow (SQLite backend).
4. Serving (src/api.py & app/streamlit_app.py): Exposes /health and /ask endpoints via FastAPI alongside a Streamlit interface for live queries and benchmark runs.

Evaluation Results & Sample Queries

Running the benchmark dataset via src/evaluate.py logs the following baseline metrics to MLflow:

Metric	Score	Engineering Notes
Retrieval Recall@2
	100.0%	The ground-truth protocol consistently appears within the top 2 retrieved chunks across all benchmark queries.
Answer Faithfulness
	74.2%	Multi-step guidelines (such as the Hour-1 Bundle) occasionally rank #2 behind shorter, keyword-dense chunks, causing top-1 extractive answers to miss secondary details.

Evaluation Results & Sample QueriesExport to Sheets

Example System Behavior

• High-Confidence Match (>= 0.80 Threshold):
	• Query: "Which vasopressor is recommended first-line in septic shock?"
	• Result: Retrieves sepsis_protocol.txt (Cosine Similarity: 0.8581 — High Relevance), returning Protocol 2 recommending norepinephrine first-line and vasopressin/epinephrine second-line.
• Cross-Protocol Antimicrobial Query (>= 0.80 Threshold):
	• Query: "When should broad-spectrum antimicrobials be administered in sepsis?"
	• Result: Retrieves antibiotic_stewardship.txt (Cosine Similarity: 0.8292 — High Relevance), specifying the 1-hour administration window for septic shock and 3-hour window without shock.
• Confidence Guardrail Triggered (< 0.80 Threshold):
	• Query: "What is the target mean arterial pressure (MAP) in septic shock?"
	• Result: Ranks Protocol 2 first (0.7235 — Below 0.80 Threshold) due to keyword overlap, prompting the user to inspect Source 2 (sepsis_protocol.txt, Protocol 1: Hour-1 Bundle) where MAP >= 65 mmHg is defined.

Tech Stack

• Vector Store: Qdrant (local persistent storage)
• Embeddings: BAAI/bge-small-en-v1.5 via sentence-transformers
• Generation: OpenAI API (gpt-4o-mini) with extractive fallback
• API & UI: FastAPI, Pydantic, Streamlit
• Experiment Tracking: MLflow (SQLite backend)
• Quality & Deployment: Pytest, Ruff, GitHub Actions, Docker Compose

Project Structure

Show Code
Download diagram SVG

Local Setup

Clone the repository and create a Python 3.12 virtual environment:
bash
git clone https://github.com/BataSocko/clinical-rag-llmops.git
cd clinical-rag-llmops
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
Use code with caution.
Index the clinical protocols and run the evaluation benchmark:
bash
python -m src.ingest
python -m src.evaluate
Use code with caution.
Start the FastAPI service or the Streamlit app:
bash
uvicorn src.api:app --reload
# or
streamlit run app/streamlit_app.py
Use code with caution.

Testing & CI

Run linting and unit/regression tests locally (the same checks run automatically on push via GitHub Actions):
bash
ruff check src tests app
pytest -v
Use code with caution.

Docker Deployment

Build and start both the API and Streamlit containers:
bash
docker compose up --build
Use code with caution.
• FastAPI Docs: http://localhost:8000/docs
• Streamlit UI: http://localhost:8501

Future Improvements

• Add a cross-encoder re-ranker on top of Qdrant's top-k candidates to promote #2 ground-truth chunks to #1 and raise Answer Faithfulness.
• Sub-chunk multi-item protocols (such as the Hour-1 Bundle) into individual clinical directives for higher cosine similarity on targeted queries.

