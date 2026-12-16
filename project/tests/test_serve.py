"""Tests of the NPC dialogue prototype service.   python -m pytest project/tests"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("NPC_LOG_DIR", str(tmp_path))
    from fastapi.testclient import TestClient
    from serve import app
    with TestClient(app) as c:
        yield c


REQ = {"personality": "greedy", "action": "gave_gift", "relationship": "neutral", "n": 2, "seed": 1}


def test_health_and_labels(client):
    assert client.get("/health").json()["status"] == "ok"
    lab = client.get("/labels").json()
    assert len(lab["personality"]) == 8 and len(lab["action"]) == 10 and len(lab["relationship"]) == 3


def test_generate_returns_lines_and_is_reproducible_with_seed(client):
    a = client.post("/generate", json=REQ).json()
    b = client.post("/generate", json=REQ).json()
    assert len(a["lines"]) == 2 and all(isinstance(t, str) and t for t in a["lines"])
    assert a["lines"] == b["lines"]


@pytest.mark.parametrize("bad", [{"personality": "evil"}, {"action": "danced"}, {"relationship": "married"},
                                 {"n": 0}, {"n": 50}, {"temperature": 0}, {"temperature": 3}])
def test_invalid_requests_give_400(client, bad):
    r = client.post("/generate", json={**REQ, **bad})
    assert r.status_code == 400 and r.json()["detail"]


def test_requests_are_logged(client, tmp_path):
    client.post("/generate", json=REQ)
    assert len((tmp_path / "requests.jsonl").read_text().splitlines()) == 1
