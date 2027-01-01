from fastapi.testclient import TestClient

from src.api import app
from src.evaluate import evaluate_rag


def test_health_endpoint() -> None:
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"


def test_ask_endpoint_returns_citations() -> None:
    with TestClient(app) as client:
        payload = {"question": "What is the first-line vasopressor for septic shock?"}
        response = client.post("/ask", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "Norepinephrine" in data["answer"]
        assert len(data["sources"]) > 0


def test_ask_endpoint_handles_boundary_fluid_query() -> None:
    with TestClient(app) as client:
        payload = {
            "question": "What is the recommended fluid volume for hypotension in sepsis?"
        }
        response = client.post("/ask", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "30 mL/kg" in data["answer"]


def test_ask_endpoint_abstains_on_out_of_scope_query() -> None:
    with TestClient(app) as client:
        payload = {
            "question": "What is the recommended loading dose of amiodarone for atrial fibrillation?"
        }
        response = client.post("/ask", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "Not in the clinical protocols" in data["answer"]


def test_rag_evaluation_thresholds() -> None:
    results = evaluate_rag()
    default_run = next(r for r in results if r["confidence_threshold"] == 0.75)

    assert default_run["recall_at_k"] >= 0.8
    assert default_run["avg_faithfulness"] >= 0.7
    assert default_run["abstention_rate"] >= 0.65
    assert default_run["false_refusal_rate"] == 0.0
