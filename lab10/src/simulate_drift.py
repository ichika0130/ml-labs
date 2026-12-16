"""Drift demonstration against the running service.

    python lab10/src/simulate_drift.py [--url http://127.0.0.1:8000]

Phase 1: 300 normal requests (regression-set images). Phase 2: 300 requests with the same images
brightened by +0.10 (simulating, e.g., a new camera or lighting). The service checks drift by itself
every 100 requests on the last 200; this script also calls GET /drift after each phase.
"""
import argparse
import json
import sys
from pathlib import Path

import httpx
import numpy as np

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from transforms import brighten  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8000")
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--delta", type=float, default=0.10)
a = ap.parse_args()

d = np.load(SRC.parent / "model" / "regression_set.npz")
x = d["images"].astype(np.float32) / 255
with httpx.Client(base_url=a.url, timeout=30) as c:
    for phase, imgs in [("normal", x[:a.n]), (f"brightness +{a.delta:.2f}", brighten(x[a.n:2 * a.n], a.delta))]:
        for img in imgs:
            c.post("/predict", json={"image": img.tolist()}).raise_for_status()
        print(f"after phase '{phase}':", json.dumps(c.get("/drift").json()), flush=True)
