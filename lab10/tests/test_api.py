"""API tests with FastAPI's TestClient."""
import json

import numpy as np


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_version"].startswith("lab7-baseline")
    assert body["model_loads"] == 1


def test_predict_returns_valid_distribution(client, regression_set):
    x, y = regression_set
    r = client.post("/predict", json={"image": x[0].tolist()})
    assert r.status_code == 200
    body = r.json()
    p = np.array(body["probabilities"])
    assert p.shape == (10,) and np.all(p >= 0) and abs(p.sum() - 1) < 1e-5
    assert body["prediction"] == int(p.argmax()) and abs(body["confidence"] - p.max()) < 1e-6
    assert body["label"] and body["latency_ms"] > 0


def test_model_is_loaded_once(client, regression_set):
    x, _ = regression_set
    for i in range(5):
        client.post("/predict", json={"image": x[i].tolist()})
    assert client.get("/health").json()["model_loads"] == 1


def test_wrong_shape_gives_400(client):
    r = client.post("/predict", json={"image": [[0.0] * 28] * 27})
    assert r.status_code == 400 and "shape" in r.json()["detail"]


def test_out_of_range_gives_400(client):
    r = client.post("/predict", json={"image": [[255.0] * 28] * 28})
    assert r.status_code == 400 and "[0, 1]" in r.json()["detail"]


def test_missing_field_and_wrong_type_give_400(client):
    assert client.post("/predict", json={}).status_code == 400
    assert client.post("/predict", json={"image": "cat"}).status_code == 400
    r = client.post("/predict", content=b"not json", headers={"content-type": "application/json"})
    assert r.status_code == 400


def test_every_request_is_logged(client, regression_set, tmp_path):
    x, _ = regression_set
    client.post("/predict", json={"image": x[0].tolist()})
    client.post("/predict", json={"image": x[1].tolist()})
    client.post("/predict", json={"image": [[2.0] * 28] * 28})          # rejected: not logged
    lines = (tmp_path / "logs" / "requests.jsonl").read_text().splitlines()
    assert len(lines) == 2
    rec = json.loads(lines[0])
    assert set(rec) >= {"time", "input_hash", "prediction", "confidence", "latency_ms"}
