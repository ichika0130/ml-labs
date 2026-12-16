import sys
from pathlib import Path

import numpy as np
import pytest

LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB / "src"))


@pytest.fixture(scope="session")
def regression_set():
    d = np.load(LAB / "model" / "regression_set.npz")
    return d["images"].astype(np.float32) / 255, d["labels"]


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """A TestClient whose request log goes to a temporary folder (start-up runs inside `with`)."""
    monkeypatch.setenv("LAB10_LOG_DIR", str(tmp_path / "logs"))
    from fastapi.testclient import TestClient
    from service import app
    with TestClient(app) as c:
        yield c
