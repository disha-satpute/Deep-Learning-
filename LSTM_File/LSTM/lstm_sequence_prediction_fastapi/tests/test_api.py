from fastapi.testclient import TestClient

from src.api import app


client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code in (200, 503)


def test_predict_validation():
    response = client.post("/predict", json={"text": "hello", "num_words": 1})
    assert response.status_code == 400
