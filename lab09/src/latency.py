"""Tasks 2 and 7: single-sample latency, cold start, and the sessions for the runtime comparison.

    python src/latency.py all
        -> results/latency_sessions.json  (5 independent sessions x {PyTorch, ONNX Runtime} x {1, 4} threads)
           results/cold_start.json        (5 new processes, first 20 calls timed one by one)
    python src/latency.py session --runtime torch --threads 1    (one session; used by "all")
    python src/latency.py cold --runtime torch                   (one cold start; used by "all")

Every session is a new Python process that loads the model, does 10 warm-up calls (recorded)
and 100 timed calls on the same 100 test images (seed 42). Sessions are interleaved:
torch-1, ort-1, torch-4, ort-4, then again, 5 times.
"""
import argparse
import json
import subprocess
import sys
import time

T_START = time.perf_counter()
import torch  # noqa: E402

T_TORCH = time.perf_counter()
from bench_common import (REPS, WARMUP, env_info, load_fp32, ort_session, stats_ms,  # noqa: E402
                          test_images, write_json)

SESSIONS = 5
COLD_RUNS = 5
COLD_CALLS = 20


def make_call(runtime, threads):
    if runtime == "torch":
        torch.set_num_threads(threads)
        model = load_fp32("baseline")
        return lambda x: model(x)
    sess = ort_session(threads)
    return lambda x: sess.run(None, {"input": x.numpy()})


def session(runtime, threads):
    images = test_images(REPS)
    call = make_call(runtime, threads)
    warm, timed = [], []
    with torch.inference_mode():
        for i in range(WARMUP):
            x = images[i:i + 1]
            t0 = time.perf_counter()
            call(x)
            warm.append(time.perf_counter() - t0)
        for i in range(REPS):
            x = images[i:i + 1]
            t0 = time.perf_counter()
            call(x)
            timed.append(time.perf_counter() - t0)
    return {"runtime": runtime, "threads": threads, "env": env_info(threads),
            "warmup_s": warm, "timed_s": timed, "stats_ms": stats_ms(timed)}


def cold(runtime):
    t_imports = T_TORCH - T_START
    images = test_images(COLD_CALLS)
    t0 = time.perf_counter()
    call = make_call(runtime, 1)
    t_load = time.perf_counter() - t0
    calls = []
    with torch.inference_mode():
        for i in range(COLD_CALLS):
            t0 = time.perf_counter()
            call(images[i:i + 1])
            calls.append(time.perf_counter() - t0)
    return {"runtime": runtime, "threads": 1, "import_torch_s": t_imports, "load_model_s": t_load,
            "calls_s": calls}


def run_child(args):
    out = subprocess.run([sys.executable, __file__] + args, capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["all", "session", "cold"])
    p.add_argument("--runtime", choices=["torch", "ort"], default="torch")
    p.add_argument("--threads", type=int, default=1)
    a = p.parse_args()
    if a.cmd == "session":
        print(json.dumps(session(a.runtime, a.threads)))
        return
    if a.cmd == "cold":
        print(json.dumps(cold(a.runtime)))
        return
    sessions = []
    for rep in range(SESSIONS):
        for threads in (1, 4):
            for runtime in ("torch", "ort"):
                r = run_child(["session", "--runtime", runtime, "--threads", str(threads)])
                r["session"] = rep + 1
                sessions.append(r)
                print(rep + 1, runtime, threads, r["stats_ms"], flush=True)
    write_json("latency_sessions.json", {"protocol": {"warmup": WARMUP, "reps": REPS, "sessions": SESSIONS,
                                                       "seed": 42}, "sessions": sessions})
    colds = []
    for rep in range(COLD_RUNS):
        for runtime in ("torch", "ort"):
            r = run_child(["cold", "--runtime", runtime])
            r["run"] = rep + 1
            colds.append(r)
            print("cold", rep + 1, runtime, round(r["calls_s"][0] * 1e3, 3), "ms first call", flush=True)
    write_json("cold_start.json", {"runs": colds})


if __name__ == "__main__":
    main()
