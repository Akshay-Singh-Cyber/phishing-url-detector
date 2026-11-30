import importlib

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture()
def client(trained_model, monkeypatch):
    model_path, _ = trained_model
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    import phishdetect.predictor as predictor
    import app.main as main
    importlib.reload(predictor)   # pick up MODEL_PATH
    importlib.reload(main)
    with TestClient(main.app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict(client):
    r = client.post("/predict", json={"url": "http://10.0.0.7/sbi/login.php"})
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in {"phishing", "legitimate"}
    assert 0 <= body["phishing_probability"] <= 1


def test_predict_batch(client):
    r = client.post("/predict/batch", json={"urls": ["https://www.google.com", "http://bit.ly/x"]})
    assert r.status_code == 200
    assert len(r.json()) == 2


def test_validation(client):
    assert client.post("/predict", json={"url": ""}).status_code == 422
    assert client.post("/predict", json={}).status_code == 422
    assert client.post("/predict/batch", json={"urls": []}).status_code == 422
