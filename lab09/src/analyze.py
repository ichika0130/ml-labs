"""Tasks 2 and 7: statistics and plots from results/latency_sessions.json and cold_start.json.

    python src/analyze.py
    -> results/latency_summary.csv, results/latency_histogram.png, results/cold_start.png,
       results/cold_start_summary.csv, results/runtime_comparison.csv
"""
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bench_common import RESULTS_DIR, read_json, stats_ms, write_csv

LABEL = {"torch": "PyTorch", "ort": "ONNX Runtime"}
BOOT = 10_000


def configs(sessions):
    out = {}
    for s in sessions:
        out.setdefault((s["runtime"], s["threads"]), []).append(s)
    return out


def latency_summary(cfgs):
    rows = []
    for (rt, th), ss in cfgs.items():
        pooled = [t for s in ss for t in s["timed_s"]]
        meds = [s["stats_ms"]["p50"] for s in ss]
        st = stats_ms(pooled)
        rows.append({"runtime": LABEL[rt], "threads": th, "sessions": len(ss), "calls": len(pooled),
                     **{f"pooled_{k}_ms": v for k, v in st.items() if k != "n"},
                     "session_p50s_ms": " / ".join(f"{m:.4f}" for m in meds),
                     "session_p50_range_ms": round(max(meds) - min(meds), 4),
                     "session_p50_cv_pct": round(100 * np.std(meds, ddof=1) / np.mean(meds), 2),
                     "session_p95s_ms": " / ".join(f"{s['stats_ms']['p95']:.4f}" for s in ss),
                     "session_p99s_ms": " / ".join(f"{s['stats_ms']['p99']:.4f}" for s in ss),
                     "mean_warmup_call1_ms": round(1e3 * np.mean([s["warmup_s"][0] for s in ss]), 4)})
        print(rows[-1])
    write_csv("latency_summary.csv", rows)


def histogram(cfgs):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, th in zip(axes, (1, 4)):
        for rt, color in (("torch", "tab:blue"), ("ort", "tab:orange")):
            ss = cfgs[(rt, th)]
            t = np.array([x for s in ss for x in s["timed_s"]]) * 1e3
            p50, p95, p99 = np.percentile(t, [50, 95, 99])
            ax.hist(t, bins=np.logspace(np.log10(t.min() * 0.9), np.log10(t.max() * 1.1), 60), color=color, alpha=0.6,
                    label=f"{LABEL[rt]}: p50 {p50:.3f}, p95 {p95:.3f}, p99 {p99:.3f} ms")
            for v, ls in ((p50, "-"), (p95, "--"), (p99, ":")):
                ax.axvline(v, color=color, linestyle=ls, linewidth=1)
        ax.set_xscale("log")
        ax.set_xlabel("latency per call (ms, log)")
        ax.set_ylabel("calls")
        ax.set_title(f"Single-sample latency, {th} thread(s), 5 sessions x 100 calls")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "latency_histogram.png", dpi=150)
    plt.close(fig)


def cold_start(cfgs):
    runs = read_json("cold_start.json")["runs"]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    rows = []
    for rt, color in (("torch", "tab:blue"), ("ort", "tab:orange")):
        rs = [r for r in runs if r["runtime"] == rt]
        calls = np.array([r["calls_s"] for r in rs]) * 1e3
        for c in calls:
            ax.plot(range(1, calls.shape[1] + 1), c, color=color, alpha=0.3)
        ax.plot(range(1, calls.shape[1] + 1), np.median(calls, axis=0), color=color, marker="o",
                label=f"{LABEL[rt]} (median of {len(rs)} new processes)")
        steady = np.median([s["stats_ms"]["p50"] for s in cfgs[(rt, 1)]])
        ax.axhline(steady, color=color, linestyle=":", linewidth=1)
        rows.append({"runtime": LABEL[rt], "runs": len(rs),
                     "import_torch_s_median": round(float(np.median([r["import_torch_s"] for r in rs])), 3),
                     "load_model_s_median": round(float(np.median([r["load_model_s"] for r in rs])), 4),
                     "first_call_ms_median": round(float(np.median(calls[:, 0])), 3),
                     "second_call_ms_median": round(float(np.median(calls[:, 1])), 3),
                     "calls_3_to_20_ms_median": round(float(np.median(calls[:, 2:])), 4),
                     "steady_state_p50_ms": round(float(steady), 4),
                     "first_call_vs_steady": round(float(np.median(calls[:, 0]) / steady), 1)})
        print(rows[-1])
    ax.set_yscale("log")
    ax.set_xticks(range(1, 21))
    ax.set_xlabel("call number after loading the model (new process)")
    ax.set_ylabel("latency (ms, log)")
    ax.set_title("Cold start: first 20 calls, 1 thread (dotted: steady-state p50)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "cold_start.png", dpi=150)
    plt.close(fig)
    write_csv("cold_start_summary.csv", rows)


def compare(cfgs):
    rng = np.random.default_rng(42)
    rows = []
    for th in (1, 4):
        a, b = cfgs[("torch", th)], cfgs[("ort", th)]
        ma = [s["stats_ms"]["p50"] for s in a]
        mb = [s["stats_ms"]["p50"] for s in b]
        ta = [np.array(s["timed_s"]) for s in a]
        tb = [np.array(s["timed_s"]) for s in b]
        ratios = []
        for _ in range(BOOT):         # resample sessions, then calls inside each chosen session
            sa = [ta[i][rng.integers(0, len(ta[i]), len(ta[i]))] for i in rng.integers(0, len(ta), len(ta))]
            sb = [tb[i][rng.integers(0, len(tb[i]), len(tb[i]))] for i in rng.integers(0, len(tb), len(tb))]
            ratios.append(np.median(np.concatenate(sa)) / np.median(np.concatenate(sb)))
        lo, hi = np.percentile(ratios, [2.5, 97.5])
        diff = np.median(ma) - np.median(mb)
        run_to_run = max(max(ma) - min(ma), max(mb) - min(mb))
        rows.append({"threads": th, "pytorch_p50_ms_median_of_sessions": round(float(np.median(ma)), 4),
                     "ort_p50_ms_median_of_sessions": round(float(np.median(mb)), 4),
                     "difference_ms": round(float(diff), 4),
                     "ratio_pytorch_over_ort": round(float(np.median(ma) / np.median(mb)), 3),
                     "bootstrap95_ratio_low": round(float(lo), 3), "bootstrap95_ratio_high": round(float(hi), 3),
                     "run_to_run_range_ms_max_of_both": round(float(run_to_run), 4),
                     "every_ort_session_faster_than_every_pytorch_session": max(mb) < min(ma),
                     "difference_exceeds_run_to_run": abs(diff) > run_to_run and not (lo <= 1 <= hi)})
        print(rows[-1])
    write_csv("runtime_comparison.csv", rows)


def main():
    cfgs = configs(read_json("latency_sessions.json")["sessions"])
    latency_summary(cfgs)
    histogram(cfgs)
    cold_start(cfgs)
    compare(cfgs)


if __name__ == "__main__":
    main()
