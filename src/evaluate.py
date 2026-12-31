import mlflow

from src.config import settings
from src.ingest import run_ingestion
from src.rag_engine import ClinicalRAG

EVAL_DATASET = [
    {
        "question": "How much crystalloid fluid should be given for hypotension in sepsis?",
        "expected_keyword": "30 mL/kg",
    },
    {
        "question": "What is the first-line vasopressor for septic shock?",
        "expected_keyword": "Norepinephrine",
    },
    {
        "question": "What dose of hydrocortisone is suggested for refractory septic shock?",
        "expected_keyword": "200 mg/day",
    },
]


def compute_faithfulness(answer: str, contexts: list[dict]) -> float:
    if not contexts:
        return 0.0
    context_words = set(" ".join(c["text"].lower() for c in contexts).split())
    answer_words = [w.strip(".,():") for w in answer.lower().split() if len(w) > 4]
    if not answer_words:
        return 0.0
    overlap = sum(1 for w in answer_words if w in context_words)
    return round(overlap / len(answer_words), 4)


def evaluate_rag(rag: ClinicalRAG | None = None) -> dict:
    owns_rag = rag is None
    if owns_rag:
        rag = ClinicalRAG()

    try:
        run_ingestion(client=rag.client)

        recall_hits = 0
        faithfulness_scores = []

        for item in EVAL_DATASET:
            result = rag.ask(item["question"])
            retrieved_text = " ".join(src["text"] for src in result["sources"])

            if item["expected_keyword"].lower() in retrieved_text.lower():
                recall_hits += 1

            score = compute_faithfulness(result["answer"], result["sources"])
            faithfulness_scores.append(score)

        recall_at_k = round(recall_hits / len(EVAL_DATASET), 4)
        avg_faithfulness = round(sum(faithfulness_scores) / len(faithfulness_scores), 4)

        mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
        mlflow.set_experiment("clinical-rag-evaluation")

        with mlflow.start_run():
            mlflow.log_param("embedding_model", settings.EMBEDDING_MODEL)
            mlflow.log_param("chunk_size", settings.CHUNK_SIZE)
            mlflow.log_param("top_k", settings.TOP_K)
            mlflow.log_metric("recall_at_k", recall_at_k)
            mlflow.log_metric("avg_faithfulness", avg_faithfulness)

        metrics = {"recall_at_k": recall_at_k, "avg_faithfulness": avg_faithfulness}
        print(f"Evaluation Results: {metrics}")
        return metrics
    finally:
        if owns_rag:
            rag.close()


if __name__ == "__main__":
    evaluate_rag()
