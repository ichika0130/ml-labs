"""Shared helpers for Lab 9 (protocol in lab09/protocol.md).

The model and data come from Labs 7 and 8: lab08/src is put on the import path, which in turn
loads the Lab 7 CNN and data split. The ONNX file is the Lab 8 export (lab08/checkpoints, or
LAB08_EXPORT_DIR if set).
"""
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

LAB_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = LAB_DIR.parent
RESULTS_DIR = LAB_DIR / "results"
sys.path.insert(0, str(REPO_DIR / "lab08" / "src"))

from shared import EXPORT_DIR, load_data, load_fp32  # noqa: E402  (Lab 8 -> Lab 7)

SEED = 42
WARMUP = 10
REPS = 100
ONNX_FILE = EXPORT_DIR / "baseline.onnx"


def test_images(n=REPS, seed=SEED):
    """The same n real test images for every run (seed 42), normalised as in training."""
    x = load_data()["test"][0]
    idx = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))[:n]
    return x[idx].contiguous()


def stats_ms(times_s):
    t = np.asarray(times_s) * 1e3
    return {"n": len(t), "p50": round(float(np.percentile(t, 50)), 4),
            "p95": round(float(np.percentile(t, 95)), 4), "p99": round(float(np.percentile(t, 99)), 4),
            "mean": round(float(t.mean()), 4), "std": round(float(t.std(ddof=1)), 4),
            "min": round(float(t.min()), 4), "max": round(float(t.max()), 4)}


def env_info(threads=None):
    return {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
            "cpu_count": os.cpu_count(), "threads": threads if threads is not None else torch.get_num_threads(),
            "loadavg_1_5_15": [round(v, 2) for v in os.getloadavg()],
            "time": time.strftime("%Y-%m-%d %H:%M:%S")}


def write_json(name, obj):
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / name).write_text(json.dumps(obj, indent=2) + "\n")


def read_json(name):
    return json.loads((RESULTS_DIR / name).read_text())


def write_csv(name, rows):
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def ort_session(threads):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    return ort.InferenceSession(str(ONNX_FILE), so, providers=["CPUExecutionProvider"])


__all__ = ["load_fp32", "load_data"]
