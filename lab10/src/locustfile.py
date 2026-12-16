"""Locust load test (Lab 10, task 4): each simulated user sends /predict requests back to back (no wait time),
using images from the fixed regression set, so the number of users is the number of requests in flight.

    locust -f lab10/src/locustfile.py --headless -H http://127.0.0.1:8000 -u 10 -r 10 -t 30s --csv out
"""
import json
import os
from pathlib import Path

import numpy as np
from locust import HttpUser, constant, events, task

_d = np.load(Path(__file__).resolve().parent.parent / "model" / "regression_set.npz")
PAYLOADS = [{"image": (img.astype(np.float32) / 255).tolist()} for img in _d["images"][:200]]


# Locust rounds percentiles below 100 ms to whole milliseconds, too coarse for a ~1 ms model.
# The exact response time of every request is therefore also kept and written at the end.
TIMES = []


@events.request.add_listener
def _record(response_time, exception, **_kw):
    TIMES.append(None if exception else response_time)


@events.quitting.add_listener
def _dump(environment, **_kw):
    out = os.environ.get("LOCUST_TIMES_OUT")
    if out:
        Path(out).write_text(json.dumps(TIMES))


class Client(HttpUser):
    wait_time = constant(0)

    def on_start(self):
        self.i = 0

    @task
    def predict(self):
        self.client.post("/predict", json=PAYLOADS[self.i % len(PAYLOADS)], name="/predict")
        self.i += 1
