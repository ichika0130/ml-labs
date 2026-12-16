"""Drift detection, alerting and the retraining policy."""
import json

import numpy as np

from monitoring import Monitor, drift_check, psi
from retrain_policy import should_retrain


def test_psi_zero_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0.28, 0.08, 5000)
    assert psi(ref, rng.normal(0.28, 0.08, 500)) < 0.1
    assert psi(ref, rng.normal(0.45, 0.08, 500)) > 0.2


def test_no_alert_without_drift_and_alert_with_drift():
    rng = np.random.default_rng(1)
    ref = rng.normal(0.28, 0.08, 5000)
    assert not drift_check(ref, rng.normal(0.28, 0.08, 200))["alert"]
    res = drift_check(ref, rng.normal(0.40, 0.08, 200))
    assert res["alert"] and res["ks_p"] < 0.01 and res["psi"] > 0.2


def test_monitor_writes_alert_file(tmp_path):
    rng = np.random.default_rng(2)
    mon = Monitor(tmp_path, rng.normal(0.28, 0.08, 5000), window=100, check_every=100)
    for v in rng.normal(0.5, 0.05, 100):
        mon.log_request({"time": "t", "input_hash": "h", "prediction": 0, "confidence": 1.0,
                         "latency_ms": 1.0, "input_mean": float(v)})
    alerts = (tmp_path / "alerts.jsonl").read_text().splitlines()
    assert len(alerts) == 1 and json.loads(alerts[0])["alert"]


def test_retrain_after_three_consecutive_alert_days():
    assert should_retrain([True, True, True])[0]
    assert should_retrain([False, True, True, True])[0]
    assert not should_retrain([True, True, False])[0]
    assert not should_retrain([True, False, True, True])[0]


def test_retrain_on_accuracy_drop_over_five_points():
    assert should_retrain([], accuracy=0.86)[0]
    assert not should_retrain([], accuracy=0.88)[0]
