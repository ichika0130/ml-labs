"""Request logging, drift detection and alerting.

Every request is appended to logs/requests.jsonl: time, input hash, prediction, confidence,
latency, and the input's mean intensity (the feature used for drift detection).
Drift: the mean intensity of the most recent requests is compared with the same feature on
5,000 training images (model/reference.npz) with the two-sample Kolmogorov-Smirnov test and the
population stability index (PSI, 10 bins at the reference deciles). Alert if p < 0.01 or PSI > 0.2;
an alert is written to logs/alerts.jsonl and to the service log.
"""
import json
import logging
import threading
import time
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

KS_ALPHA = 0.01
PSI_LIMIT = 0.2
log = logging.getLogger("lab10.monitoring")


def psi(reference, current, bins=10, eps=1e-4) -> float:
    """Population stability index with bin edges at the reference quantiles."""
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / len(current)
    ref, cur = np.clip(ref, eps, None), np.clip(cur, eps, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def drift_check(reference, current) -> dict:
    ks = ks_2samp(reference, current)
    p = psi(reference, current)
    return {"n": int(len(current)), "ks_stat": round(float(ks.statistic), 4), "ks_p": float(ks.pvalue),
            "psi": round(p, 4), "alert": bool(ks.pvalue < KS_ALPHA or p > PSI_LIMIT),
            "current_mean": round(float(np.mean(current)), 4),
            "reference_mean": round(float(np.mean(reference)), 4)}


class Monitor:
    """Thread-safe request log + periodic drift check (every `check_every` requests)."""

    def __init__(self, log_dir: Path, reference, window=200, check_every=100):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.requests_path = self.log_dir / "requests.jsonl"
        self.alerts_path = self.log_dir / "alerts.jsonl"
        self.reference = np.asarray(reference, float)
        self.window, self.check_every = window, check_every
        self.recent = []                      # last `window` feature values, kept in memory
        self.count = 0
        self.lock = threading.Lock()

    def log_request(self, record: dict) -> None:
        with self.lock:
            with open(self.requests_path, "a") as f:
                f.write(json.dumps(record) + "\n")
            self.recent.append(record["input_mean"])
            self.recent = self.recent[-self.window:]
            self.count += 1
            due = self.count % self.check_every == 0 and len(self.recent) >= self.window
        if due:
            self.check()

    def check(self, window=None, source="auto") -> dict:
        with self.lock:
            current = list(self.recent[-(window or self.window):])
        if len(current) < 20:
            return {"n": len(current), "alert": False, "note": "not enough requests for a drift check"}
        res = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": source, "requests_seen": self.count,
               **drift_check(self.reference, current)}
        if res["alert"]:
            log.warning("DRIFT ALERT: KS p=%.3g, PSI=%.3f (mean intensity %.3f vs %.3f in training)",
                        res["ks_p"], res["psi"], res["current_mean"], res["reference_mean"])
            with self.lock, open(self.alerts_path, "a") as f:
                f.write(json.dumps(res) + "\n")
        else:
            log.info("drift check ok (%s, %d requests): KS p=%.3g, PSI=%.3f", source, self.count,
                     res["ks_p"], res["psi"])
        return res
