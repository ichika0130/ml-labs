"""Where the single-request server time goes (1 thread, no load): each step of /predict timed
separately over 2,000 calls, in-process, without HTTP.   -> results/latency_breakdown.csv"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

SRC = Path(__file__).resolve().parent
LAB = SRC.parent
sys.path.insert(0, str(SRC))
from model_def import CNN  # noqa: E402
from preprocess import input_hash, to_tensor, validate  # noqa: E402

torch.set_num_threads(1)
ck = torch.load(LAB / "model" / "model.pt", map_location="cpu")
model = CNN(**ck["arch"])
model.load_state_dict(ck["state_dict"])
model.eval()
imgs = np.load(LAB / "model" / "regression_set.npz")["images"][:200].astype(np.float32) / 255
payloads = [json.dumps({"image": im.tolist()}) for im in imgs]

steps = {"json parse": [], "validate (list -> array, checks)": [], "standardise": [],
         "model forward": [], "softmax + output": [], "input hash": []}
for i in range(2200):
    s = payloads[i % 200]
    t = [time.perf_counter()]
    body = json.loads(s); t.append(time.perf_counter())
    arr = validate(body["image"]); t.append(time.perf_counter())
    x = to_tensor(arr, ck["mean"], ck["std"]); t.append(time.perf_counter())
    with torch.no_grad():
        out = model(x)
    t.append(time.perf_counter())
    p = torch.softmax(out, 1)[0]
    _ = [float(v) for v in p]; t.append(time.perf_counter())
    input_hash(arr); t.append(time.perf_counter())
    if i >= 200:                                            # first 200 = warm-up
        for k, name in enumerate(steps):
            steps[name].append(1e3 * (t[k + 1] - t[k]))
rows = [{"step": k, "p50_ms": round(float(np.median(v)), 4), "mean_ms": round(float(np.mean(v)), 4)}
        for k, v in steps.items()]
rows.append({"step": "total", "p50_ms": round(sum(r["p50_ms"] for r in rows), 4),
             "mean_ms": round(sum(r["mean_ms"] for r in rows), 4)})
with open(LAB / "results" / "latency_breakdown.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(r)
