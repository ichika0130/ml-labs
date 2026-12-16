"""Task 5: roofline-style experiment.

    python src/roofline.py   -> results/roofline.csv, results/roofline.png

- Matrix multiplication (float32, torch.mm) for n in SIZES: achieved FLOP/s = 2 n^3 / time.
  Arithmetic intensity (minimum traffic: read A, B, write C once) = 2 n^3 / (3 * 4 n^2) = n / 6 FLOP/byte.
- Element-wise add c = a + b (float32, N elements, output preallocated): achieved bandwidth =
  3 * 4 * N / time; intensity = N / (12 N) = 1/12 FLOP/byte.
Both with 1 thread and with all vCPUs. 3 interleaved rounds, median over rounds.

Peaks (see report): Apple publishes the memory bandwidth of the M5 (153 GB/s) but no CPU FLOP/s,
so the compute peak is derived from the published core frequency and the core's SIMD width (an
assumption, stated in PEAK).
"""
import os
import statistics
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from bench_common import RESULTS_DIR, SEED, env_info, write_csv, write_json

SIZES = [128, 256, 512, 1024, 2048]
ADD_SIZES = [2 ** 16, 2 ** 18, 2 ** 20, 2 ** 22, 2 ** 24, 2 ** 26]
ROUNDS = 3

PEAK = {
    "chip": "Apple M5 (MacBook Air): 4 super cores up to 4.608 GHz + 6 efficiency cores up to 3.048 GHz",
    "memory_bandwidth_GBps": 153.0,          # Apple specification
    "flop_per_cycle_per_core_fp32": 32,      # assumption: 4 x 128-bit NEON FMA pipes = 4 x 4 lanes x 2
    "super_core_GHz": 4.608,
    "vcpus": 4,
}
PEAK["compute_1core_GFLOPs"] = PEAK["flop_per_cycle_per_core_fp32"] * PEAK["super_core_GHz"]
PEAK["compute_4core_GFLOPs"] = PEAK["compute_1core_GFLOPs"] * PEAK["vcpus"]


def time_fn(fn, min_time=0.2, min_reps=5):
    fn()
    fn()                                       # warm-up
    ts = []
    t_total = time.perf_counter()
    while len(ts) < min_reps or time.perf_counter() - t_total < min_time:
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def main():
    torch.manual_seed(SEED)
    env = env_info()
    threads_list = [1, os.cpu_count()]
    mats = {n: (torch.randn(n, n), torch.randn(n, n), torch.empty(n, n)) for n in SIZES}
    # check that torch.mm is a full-precision float32 product (Lab 7 found a reduced-precision path
    # in nn.Linear on this VM)
    a, b, _ = mats[256]
    rel_err = float((a @ b - (a.double() @ b.double()).float()).abs().max() / (a.double() @ b.double()).abs().max())
    adds = {}
    per = {}
    for _ in range(ROUNDS):
        for threads in threads_list:
            torch.set_num_threads(threads)
            for n, (a, b, c) in mats.items():
                per.setdefault(("matmul", n, threads), []).append(time_fn(lambda: torch.mm(a, b, out=c)))
            for n in ADD_SIZES:
                if n not in adds:
                    adds[n] = (torch.randn(n), torch.randn(n), torch.empty(n))
                a1, b1, c1 = adds[n]
                per.setdefault(("add", n, threads), []).append(time_fn(lambda: torch.add(a1, b1, out=c1)))
    rows = []
    ridge = PEAK["compute_4core_GFLOPs"] / PEAK["memory_bandwidth_GBps"]
    for (kind, n, threads), ts in per.items():
        t = statistics.median(ts)
        if kind == "matmul":
            flops, bytes_ = 2 * n ** 3, 3 * 4 * n * n
            label = f"matmul {n}"
        else:
            flops, bytes_ = n, 3 * 4 * n
            label = f"add N=2^{int(np.log2(n))}"
        peak_c = PEAK["compute_1core_GFLOPs"] if threads == 1 else PEAK["compute_4core_GFLOPs"]
        ai = flops / bytes_
        gflops = flops / t / 1e9
        gbps = bytes_ / t / 1e9
        rows.append({"workload": label, "kind": kind, "size": n, "threads": threads,
                     "median_ms": round(t * 1e3, 5), "min_round_ms": round(min(ts) * 1e3, 5),
                     "max_round_ms": round(max(ts) * 1e3, 5),
                     "arithmetic_intensity_flop_per_byte": round(ai, 4),
                     "achieved_GFLOPs": round(gflops, 2), "achieved_GBps": round(gbps, 2),
                     "pct_of_compute_peak": round(100 * gflops / peak_c, 1),
                     "pct_of_bandwidth_peak": round(100 * gbps / PEAK["memory_bandwidth_GBps"], 1),
                     "roofline_class": "compute-bound" if ai > ridge else "memory-bound"})
        print(rows[-1], flush=True)
    write_csv("roofline.csv", rows)
    write_json("roofline_env.json", {"env": env, "peak": PEAK, "ridge_point_flop_per_byte_4core": round(ridge, 2),
                                     "matmul_rel_error_vs_fp64": rel_err})
    plot(rows, ridge)


def plot(rows, ridge):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ai = np.logspace(-2, 3, 200)
    bw = PEAK["memory_bandwidth_GBps"]
    for peak, style, lab in ((PEAK["compute_4core_GFLOPs"], "-", "4 vCPUs"), (PEAK["compute_1core_GFLOPs"], "--", "1 core")):
        ax.plot(ai, np.minimum(peak, bw * ai), "k" + style, linewidth=1,
                label=f"roofline, {lab}: {peak:.0f} GFLOP/s, {bw:.0f} GB/s")
    for kind, marker in (("matmul", "o"), ("add", "s")):
        for threads, color in ((1, "tab:orange"), (os.cpu_count(), "tab:blue")):
            rs = [r for r in rows if r["kind"] == kind and r["threads"] == threads]
            ax.scatter([r["arithmetic_intensity_flop_per_byte"] for r in rs], [r["achieved_GFLOPs"] for r in rs],
                       marker=marker, color=color, edgecolor="black", s=50,
                       label=f"{'matmul n=128..2048' if kind == 'matmul' else 'element-wise add N=2^16..2^26'}, {threads} thread(s)")
    ax.axvline(ridge, color="grey", linestyle=":", label=f"ridge point (4 vCPUs) = {ridge:.1f} FLOP/byte")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity (FLOP / byte)")
    ax.set_ylabel("achieved GFLOP/s")
    ax.set_title("Roofline (peaks: Apple M5 spec + assumed 32 FLOP/cycle/core); measured in the VM")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "roofline.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
