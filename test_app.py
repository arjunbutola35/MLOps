from pathlib import Path
from fastapi.testclient import TestClient
from app import MODEL_PATH, app


def test_health():
    assert Path(MODEL_PATH).exists(), f"Missing {MODEL_PATH}; train or commit it before testing."
    with TestClient(app) as client:
        res = client.get("/health")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "ok"
        assert data["model_loaded"] is True


def test_predict():
    payload = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    }
    with TestClient(app) as client:
        res = client.post("/predict", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert data["class_id"] in {0, 1, 2}
        assert data["species"] in {"setosa", "versicolor", "virginica"}


def test_metrics_endpoint():
    with TestClient(app) as client:
        response = client.get("/metrics")
        assert response.status_code == 200
        assert "iris_predict_requests_total" in response.text


def test_metrics():
    payload = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    }
    with TestClient(app) as client:
        pred_res = client.post("/predict", json=payload)
        assert pred_res.status_code == 200

        metrics_res = client.get("/metrics")
        assert metrics_res.status_code == 200
        assert "iris_predict_requests_total" in metrics_res.text
        assert "iris_predictions_species_total" in metrics_res.text
