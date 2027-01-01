import mlflow

from src.config import settings
from src.ingest import run_ingestion
from src.rag_engine import ClinicalRAG

EVAL_DATASET = [
    {
        "question": "How much crystalloid fluid should be given for hypotension in sepsis?",
        "expected_keyword": "30 mL/kg",
        "answerable": True,
    },
    {
        "question": "What is the recommended fluid volume for hypotension in sepsis?",
        "expected_keyword": "30 mL/kg",
        "answerable": True,
    },
    {
        "question": "What is the first-line vasopressor for septic shock?",
        "expected_keyword": "Norepinephrine",
        "answerable": True,
    },
    {
        "question": "What dose of hydrocortisone is suggested for refractory septic shock?",
        "expected_keyword": "200 mg/day",
        "answerable": True,
    },
    {
        "question": "Within what timeframe should blood cultures and lactate be measured in sepsis?",
        "expected_keyword": "Hour-1",
        "answerable": True,
    },
    {
        "question": "What is the recommended loading dose of amiodarone for atrial fibrillation?",
        "expected_keyword": None,
        "answerable": False,
    },
    {
        "question": "What pediatric weight-based dosage of epinephrine is used for anaphylaxis?",
        "expected_keyword": None,
        "answerable": False,
    },
    {
        "question": "What is the insulin infusion rate protocol for diabetic ketoacidosis?",
        "expected_keyword": None,
        "answerable": False,
    },
]

THRESHOLDS = [0.70, 0.75, 0.80, 0.85]


def compute_faithfulness(answer: str, contexts: list[dict]) -> float:
    if not contexts:
        return 0.0
    context_words = set(" ".join(c["text"].lower() for c in contexts).split())
    answer_words = [w.strip(".,():") for w in answer.lower().split() if len(w) > 4]
    if not answer_words:
        return 0.0
    overlap = sum(1 for w in answer_words if w in context_words)
    return round(overlap / len(answer_words), 4)


def evaluate_threshold(rag: ClinicalRAG, threshold: float) -> dict:
    answerable_items = [q for q in EVAL_DATASET if q["answerable"]]
    unanswerable_items = [q for q in EVAL_DATASET if not q["answerable"]]

    recall_hits = 0
    false_refusals = 0
    faithfulness_scores = []

    for item in answerable_items:
        result = rag.ask(item["question"], confidence_threshold=threshold)
        retrieved_text = " ".join(src["text"] for src in result["sources"])

        if item["expected_keyword"].lower() in retrieved_text.lower():
            recall_hits += 1

        if result["abstained"]:
            false_refusals += 1
        else:
            faithfulness_scores.append(
                compute_faithfulness(result["answer"], result["sources"])
            )

    correct_abstentions = 0
    for item in unanswerable_items:
        result = rag.ask(item["question"], confidence_threshold=threshold)
        if result["abstained"]:
            correct_abstentions += 1

    recall_at_k = round(recall_hits / len(answerable_items), 4)
    avg_faithfulness = (
        round(sum(faithfulness_scores) / len(faithfulness_scores), 4)
        if faithfulness_scores
        else 0.0
    )
    false_refusal_rate = round(false_refusals / len(answerable_items), 4)
    abstention_rate = round(correct_abstentions / len(unanswerable_items), 4)

    return {
        "confidence_threshold": threshold,
        "recall_at_k": recall_at_k,
        "avg_faithfulness": avg_faithfulness,
        "abstention_rate": abstention_rate,
        "false_refusal_rate": false_refusal_rate,
    }


def evaluate_rag(rag: ClinicalRAG | None = None) -> list[dict]:
    owns_rag = rag is None
    if owns_rag:
        rag = ClinicalRAG()

    try:
        run_ingestion(client=rag.client)

        mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
        mlflow.set_experiment("clinical-rag-evaluation")

        all_results = []
        for threshold in THRESHOLDS:
            metrics = evaluate_threshold(rag, threshold)
            with mlflow.start_run(run_name=f"threshold_{threshold:.2f}"):
                mlflow.log_param("embedding_model", settings.EMBEDDING_MODEL)
                mlflow.log_param("chunk_size", settings.CHUNK_SIZE)
                mlflow.log_param("top_k", settings.TOP_K)
                mlflow.log_param("confidence_threshold", threshold)
                mlflow.log_metric("recall_at_k", metrics["recall_at_k"])
                mlflow.log_metric("avg_faithfulness", metrics["avg_faithfulness"])
                mlflow.log_metric("abstention_rate", metrics["abstention_rate"])
                mlflow.log_metric("false_refusal_rate", metrics["false_refusal_rate"])

            print(f"Threshold {threshold:.2f} -> {metrics}")
            all_results.append(metrics)

        return all_results
    finally:
        if owns_rag:
            rag.close()


if __name__ == "__main__":
    evaluate_rag()
