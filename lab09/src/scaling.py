"""Tasks 3 and 4: throughput vs batch size, and speed-up vs thread count (PyTorch, Lab 7 CNN).

    python src/scaling.py batch     -> results/throughput_batch.csv, results/throughput_batch.png
    python src/scaling.py threads   -> results/thread_scaling.csv, results/thread_scaling.png

Protocol: real test images (seed 42); for each setting 10 warm-up calls and REPS timed calls;
3 interleaved rounds over all settings; the median over rounds of the per-round median is used.
"""
import argparse
import os
import statistics
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from bench_common import RESULTS_DIR, WARMUP, env_info, load_fp32, test_images, write_csv, write_json

BATCHES = [1, 2, 4, 8, 16, 32, 64, 128]
THREADS = [1, 2, 4, 8, "max"]
ROUNDS = 3
REPS = 50


def median_call_s(model, x, reps=REPS):
    with torch.inference_mode():
        for _ in range(WARMUP):
            model(x)
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            model(x)
            ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def cmd_batch(threads):
    torch.set_num_threads(threads)
    model = load_fp32("baseline")
    x_all = test_images(128)
    per = {b: [] for b in BATCHES}
    for _ in range(ROUNDS):
        for b in BATCHES:
            per[b].append(median_call_s(model, x_all[:b]))
    rows = []
    for b in BATCHES:
        t = statistics.median(per[b])
        rows.append({"batch": b, "threads": threads, "median_ms": round(t * 1e3, 4),
                     "min_round_ms": round(min(per[b]) * 1e3, 4), "max_round_ms": round(max(per[b]) * 1e3, 4),
                     "images_per_s": round(b / t, 1), "ms_per_image": round(t * 1e3 / b, 4)})
        print(rows[-1], flush=True)
    for r, prev in zip(rows[1:], rows):
        r["gain_vs_previous"] = round(r["images_per_s"] / prev["images_per_s"], 3)
    rows[0]["gain_vs_previous"] = ""
    write_csv(f"throughput_batch_{threads}t.csv", rows)
    return rows


def cmd_threads(batch):
    model = load_fp32("baseline")
    x = test_images(128)[:batch]
    max_t = os.cpu_count()
    settings = [max_t if t == "max" else t for t in THREADS]
    settings = list(dict.fromkeys(settings))           # "max" = 4 here, so it merges with 4
    per = {t: [] for t in settings}
    for _ in range(ROUNDS):
        for t in settings:
            torch.set_num_threads(t)
            per[t].append(median_call_s(model, x))
    t1 = statistics.median(per[1])
    rows = []
    for t in settings:
        tm = statistics.median(per[t])
        rows.append({"batch": batch, "threads": t, "is_max": t == max_t, "median_ms": round(tm * 1e3, 4),
                     "min_round_ms": round(min(per[t]) * 1e3, 4), "max_round_ms": round(max(per[t]) * 1e3, 4),
                     "speedup": round(t1 / tm, 3), "ideal_speedup": t,
                     "parallel_efficiency": round(t1 / tm / t, 3)})
        print(rows[-1], flush=True)
    return rows


def plot_batch(rows_by_threads):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for threads, rows in rows_by_threads.items():
        b = [r["batch"] for r in rows]
        axes[0].plot(b, [r["images_per_s"] for r in rows], marker="o", label=f"{threads} thread(s)")
        axes[1].plot(b, [r["ms_per_image"] for r in rows], marker="o", label=f"{threads} thread(s)")
    for ax, yl in ((axes[0], "throughput (images/s)"), (axes[1], "latency per image (ms)")):
        ax.set_xscale("log", base=2)
        ax.set_xticks(BATCHES, [str(b) for b in BATCHES])
        ax.set_xlabel("batch size")
        ax.set_ylabel(yl)
        ax.grid(alpha=0.3)
        ax.legend()
    axes[1].set_yscale("log")
    axes[0].set_title("(a) throughput vs batch size")
    axes[1].set_title("(b) time per image")
    fig.suptitle("Lab 7 CNN, PyTorch, Linux ARM VM (4 vCPUs)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "throughput_batch.png", dpi=150)
    plt.close(fig)


def plot_threads(rows_by_batch):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    allt = sorted({r["threads"] for rows in rows_by_batch.values() for r in rows})
    ax.plot(allt, allt, "k--", label="ideal linear speed-up")
    ax.axvline(os.cpu_count(), color="grey", linestyle=":", label=f"vCPUs = {os.cpu_count()} (max)")
    for batch, rows in rows_by_batch.items():
        ax.plot([r["threads"] for r in rows], [r["speedup"] for r in rows], marker="o", label=f"batch {batch}")
    ax.set_xticks(allt)
    ax.set_xlabel("threads")
    ax.set_ylabel("speed-up vs 1 thread")
    ax.set_title("Thread scaling (Lab 7 CNN, PyTorch)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "thread_scaling.png", dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["batch", "threads"])
    a = p.parse_args()
    if a.cmd == "batch":
        env = env_info()
        res = {t: cmd_batch(t) for t in (1, os.cpu_count())}
        write_csv("throughput_batch.csv", [r for rows in res.values() for r in rows])
        write_json("throughput_batch_env.json", env)
        plot_batch(res)
    else:
        env = env_info()
        res = {b: cmd_threads(b) for b in (1, 64)}
        write_csv("thread_scaling.csv", [r for rows in res.values() for r in rows])
        write_json("thread_scaling_env.json", env)
        plot_threads(res)


if __name__ == "__main__":
    main()
