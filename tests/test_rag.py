from fastapi.testclient import (
    TestClient,
)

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


def test_rag_evaluation_thresholds() -> None:
    metrics = evaluate_rag()
    assert metrics["recall_at_k"] >= 0.8
    assert metrics["avg_faithfulness"] >= 0.7
