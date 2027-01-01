import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.config import settings
from src.evaluate import evaluate_rag
from src.ingest import run_ingestion
from src.rag_engine import ClinicalRAG

st.set_page_config(page_title="Clinical RAG Assistant", page_icon="🩺", layout="wide")


@st.cache_resource
def load_rag() -> ClinicalRAG:
    if not settings.QDRANT_PATH.exists():
        run_ingestion()
    return ClinicalRAG()


rag = load_rag()

st.title("Clinical Protocol RAG & LLMOps Assistant")
st.markdown(
    "Query ICU sepsis management protocols with source citations, similarity scores, and live quality metrics."
)

with st.sidebar:
    st.header("System Controls")
    api_key = st.text_input(
        "OpenAI API Key (Optional)",
        type="password",
        help="Leave empty to use built-in extractive mode.",
    )
    if api_key:
        settings.OPENAI_API_KEY = api_key

    if st.button("Rebuild Vector Index"):
        with st.spinner("Indexing clinical protocols..."):
            count = run_ingestion(client=rag.client)
            st.success(f"Indexed {count} protocol chunks.")

    st.divider()
    st.subheader("Sample Questions")
    sample_q = st.radio(
        "Click to test:",
        [
            "What is the recommended fluid volume for hypotension in sepsis?",
            "Which vasopressor is recommended first-line in septic shock?",
            "When should hydrocortisone be administered?",
            "What is the recommended loading dose of amiodarone for atrial fibrillation?",
        ],
    )

tab1, tab2 = st.tabs(["Clinical Q&A", "LLMOps Evaluation"])

with tab1:
    user_query = st.text_input("Enter your clinical question:", value=sample_q)
    if st.button("Ask Protocol", type="primary"):
        with st.spinner("Retrieving relevant clinical guidelines..."):
            response = rag.ask(user_query)

        st.subheader("Answer")
        answer_text = response["answer"].strip()
        if answer_text and answer_text[-1] not in ".!?" and "." in answer_text:
            answer_text = answer_text.rsplit(".", 1)[0] + "."
        if response.get("abstained"):
            st.warning(answer_text)
        else:
            st.info(answer_text)

        st.subheader("Retrieved Evidence & Citations")
        for idx, src in enumerate(response["sources"], start=1):
            score = src["score"]
            if score >= 0.80:
                label = f"Source {idx}: {src['source']} (Cosine Similarity: {score:.4f} — High Relevance)"
            else:
                label = f"Source {idx}: {src['source']} (Cosine Similarity: {score:.4f} — Below 0.80 Threshold)"

            with st.expander(label, expanded=(score >= 0.80)):
                st.write(src["text"])

with tab2:
    st.subheader("Automated RAG Quality & Abstention Metrics")
    st.write(
        "Run the benchmark dataset across confidence thresholds (0.70–0.85) to evaluate Retrieval Recall@K, Faithfulness, Abstention Rate, and False Refusal Rate."
    )
    if st.button("Run Evaluation Benchmark"):
        with st.spinner("Running threshold sweep..."):
            results = evaluate_rag(rag=rag)

        default_metrics = next(
            (r for r in results if r["confidence_threshold"] == 0.80), results[0]
        )

        col1, col2, col3, col4 = st.columns(4)
        col1.metric(
            "Retrieval Recall@2", f"{default_metrics['recall_at_k'] * 100:.1f}%"
        )
        col2.metric(
            "Answer Faithfulness", f"{default_metrics['avg_faithfulness'] * 100:.1f}%"
        )
        col3.metric(
            "Abstention Rate (0.80)", f"{default_metrics['abstention_rate'] * 100:.1f}%"
        )
        col4.metric(
            "False Refusal Rate (0.80)",
            f"{default_metrics['false_refusal_rate'] * 100:.1f}%",
        )

        st.subheader("Threshold Sweep Breakdown")
        st.dataframe(results, use_container_width=True)
