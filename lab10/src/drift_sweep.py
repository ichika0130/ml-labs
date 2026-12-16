"""Offline drift study: for each input shift, the drift statistics the service would compute on a
window of 200 requests, and the accuracy the model really has on the 1,000 shifted regression images.

    python lab10/src/drift_sweep.py   -> results/drift_sweep.csv
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch

SRC = Path(__file__).resolve().parent
LAB = SRC.parent
sys.path.insert(0, str(SRC))
from model_def import CNN  # noqa: E402
from monitoring import drift_check  # noqa: E402
from transforms import SHIFTS  # noqa: E402

ck = torch.load(LAB / "model" / "model.pt", map_location="cpu")
model = CNN(**ck["arch"])
model.load_state_dict(ck["state_dict"])
model.eval()
ref = np.load(LAB / "model" / "reference.npz")["input_mean"]
d = np.load(LAB / "model" / "regression_set.npz")
x0, y = d["images"].astype(np.float32) / 255, d["labels"]
window = np.random.default_rng(0).choice(len(x0), 200, replace=False)

rows = []
for name, f in SHIFTS.items():
    x = f(x0)
    with torch.no_grad():
        acc = float((model(torch.from_numpy((x - ck["mean"]) / ck["std"]).unsqueeze(1)).argmax(1).numpy() == y).mean())
    res = drift_check(ref, x[window].mean(axis=(1, 2)))
    rows.append({"shift": name, "accuracy": round(acc, 4), "mean_intensity": res["current_mean"],
                 "ks_stat": res["ks_stat"], "ks_p": f"{res['ks_p']:.2e}", "psi": res["psi"], "alert": res["alert"]})
    print(rows[-1])
with open(LAB / "results" / "drift_sweep.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
