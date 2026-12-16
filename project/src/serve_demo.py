"""Call the running prototype for a few label combinations and time it (Lab 10 milestone evidence).

    python project/src/serve_demo.py --url http://127.0.0.1:8010  -> project/results/serve_demo.json
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import httpx

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8010")
a = ap.parse_args()
cases = [("greedy", "gave_gift", "neutral"), ("cowardly", "attacked", "hostile"),
         ("kind", "completed_quest", "friendly"), ("sarcastic", "failed_quest", "neutral"),
         ("fanatical", "stole", "hostile")]
out = {"health": None, "examples": [], "timing": {}}
with httpx.Client(base_url=a.url, timeout=60) as c:
    out["health"] = c.get("/health").json()
    for p, act, r in cases:
        res = c.post("/generate", json={"personality": p, "action": act, "relationship": r, "n": 2, "seed": 7}).json()
        out["examples"].append({"personality": p, "action": act, "relationship": r, "lines": res["lines"]})
    lat, per_tok = [], []
    for i in range(30):
        p, act, r = cases[i % len(cases)]
        t0 = time.perf_counter()
        res = c.post("/generate", json={"personality": p, "action": act, "relationship": r, "n": 1, "seed": i}).json()
        lat.append(1e3 * (time.perf_counter() - t0))
        per_tok.append(res["ms_per_token"])
    out["timing"] = {"requests": 30, "client_latency_ms_p50": round(statistics.median(lat), 1),
                     "client_latency_ms_max": round(max(lat), 1),
                     "server_ms_per_token_p50": round(statistics.median(per_tok), 3)}
dest = Path(__file__).resolve().parent.parent / "results" / "serve_demo.json"
dest.write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
