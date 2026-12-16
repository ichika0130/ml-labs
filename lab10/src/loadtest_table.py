"""Summarise the load-test levels into results/loadtest.csv (+ markdown).

Client side: exact response times recorded by the locustfile (includes HTTP, JSON parsing,
validation and queueing). Server side: latency_ms from the request log (validation + model only).
Throughput: requests completed per second over the Locust run (from Locust's stats CSV).
"""
import csv
import gzip
import json
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parent.parent
D = LAB / "results" / "loadtest"
rows = []
for users in (1, 10, 50, 100):
    times = json.loads(gzip.open(D / f"u{users}_times.json.gz", "rt").read())
    ok = np.array([t for t in times if t is not None])
    fails = sum(t is None for t in times)
    stats = next(r for r in csv.DictReader(open(D / f"u{users}_stats.csv")) if r["Name"] == "Aggregated")
    server = np.array([json.loads(line)["latency_ms"] for line in gzip.open(D / f"u{users}_server_requests.jsonl.gz", "rt")])
    p = lambda a, q: round(float(np.percentile(a, q)), 3)
    rows.append({"users": users, "requests": len(times), "failures": fails,
                 "throughput_rps": round(float(stats["Requests/s"]), 1),
                 "client_p50_ms": p(ok, 50), "client_p95_ms": p(ok, 95), "client_p99_ms": p(ok, 99),
                 "server_p50_ms": p(server, 50), "server_p95_ms": p(server, 95), "server_p99_ms": p(server, 99)})
with open(LAB / "results" / "loadtest.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
cols = list(rows[0])
md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + \
     ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
(LAB / "results" / "loadtest.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
