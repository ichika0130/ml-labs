"""Task 3 (and the numbers for task 5): size on disk, latency, FLOPs and a sparse-kernel benchmark.

    python src/measure.py sizes                      -> results/model_sizes.csv
    python src/measure.py latency --threads 1 --batch 1   (one setting per call)
                                                     -> results/latency.csv (rows are replaced)
    python src/measure.py sparse_bench               -> results/sparse_kernel_bench.csv
    python src/measure.py pool_check                 -> results/maxpool_data_dependence.csv

Latency protocol (as in Lab 3): eval mode, inference_mode, real test images. For one setting
(threads, batch) all models are measured in REPETITIONS interleaved rounds (model A, B, C, ...,
then again A, B, C, ...), so a slow phase of the machine hits every model equally (the VM speed
drifted in Lab 6). Each measurement = warm-up, then the median of RUNS calls. Reported: the
median of the per-round medians, with the min and max.
"""
import argparse
import csv
import gzip
import shutil
import statistics
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from common import RESULTS_DIR, load_data, set_seeds
from jobs import JOB_DIR, job_list, load_final
from models import PRUNABLE, flops, n_nonzero, n_params

REPETITIONS = 5
RUNS = {1: 100, 128: 15}
WARMUP = {1: 10, 128: 3}

# Models timed for latency: everything except students 2 and 3 (same architecture as seed 1).
LATENCY_SKIP = ("student_plain_seed2", "student_plain_seed3", "student_kd_seed2", "student_kd_seed3")


def finished_jobs():
    return [j["id"] for j in job_list() if (JOB_DIR / f"{j['id']}.json").exists()]


def write_csv(name, rows):
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def read_csv(name):
    path = RESULTS_DIR / name
    if not path.exists():
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


# ---- size on disk ----------------------------------------------------------------------------
def sparse_state_dict(model, layout):
    """state_dict with every prunable weight stored sparse: 'coo' (int64 index per non-zero
    per dimension + float32 value) or 'csr' (weight viewed as a 2D matrix out x in:
    int64 column index + float32 value per non-zero, plus one int64 row pointer per row)."""
    sd = {k: v.clone() for k, v in model.state_dict().items()}
    for name in PRUNABLE:
        w = sd[f"{name}.weight"]
        sd[f"{name}.weight"] = (w.to_sparse() if layout == "coo"
                                else w.reshape(w.shape[0], -1).to_sparse_csr())
    return sd


def file_size(obj, folder: Path, name: str) -> int:
    path = folder / name
    torch.save(obj, path)
    return path.stat().st_size


def gzip_size(path: Path) -> int:
    gz = path.with_suffix(path.suffix + ".gz")
    with open(path, "rb") as src, gzip.open(gz, "wb", compresslevel=9) as dst:
        shutil.copyfileobj(src, dst)
    return gz.stat().st_size


def cmd_sizes():
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for job_id in finished_jobs():
            model = load_final(job_id)
            dense = file_size(model.state_dict(), tmp, f"{job_id}_dense.pt")
            rows.append({
                "model": job_id, "params": n_params(model), "nonzero_params": n_nonzero(model),
                "dense_pt_bytes": dense,
                "dense_pt_gzip_bytes": gzip_size(tmp / f"{job_id}_dense.pt"),
                "sparse_coo_pt_bytes": file_size(sparse_state_dict(model, "coo"), tmp, "coo.pt"),
                "sparse_csr_pt_bytes": file_size(sparse_state_dict(model, "csr"), tmp, "csr.pt"),
                "flops_dense": flops(model), "flops_nonzero_weights": flops(model, True)})
    write_csv("model_sizes.csv", rows)
    for r in rows:
        print(r)


# ---- latency ---------------------------------------------------------------------------------
def time_once(model, x, runs, warmup):
    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
        ts = []
        for _ in range(runs):
            t0 = time.perf_counter()
            model(x)
            ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1e3


def cmd_latency(threads, batch, only=None):
    set_seeds()
    torch.set_num_threads(threads)
    x = load_data()["test"][0][:batch]
    ids = [j for j in finished_jobs() if j not in LATENCY_SKIP and (only is None or j in only)]
    models = {j: load_final(j).eval() for j in ids}
    per_model = {j: [] for j in ids}
    for _ in range(REPETITIONS):
        for j, m in models.items():
            per_model[j].append(time_once(m, x, RUNS[batch], WARMUP[batch]))
    setting = f"{threads}t_b{batch}"
    rows = [r for r in read_csv("latency.csv")
            if not (r["setting"] == setting and r["model"] in per_model)]
    for j, reps in per_model.items():
        rows.append({"setting": setting, "threads": threads, "batch": batch, "model": j,
                     "median_ms": round(statistics.median(reps), 4),
                     "min_rep_ms": round(min(reps), 4), "max_rep_ms": round(max(reps), 4),
                     "runs_per_rep": RUNS[batch], "reps": REPETITIONS})
        print(rows[-1])
    write_csv("latency.csv", rows)


# ---- sparse kernel benchmark -----------------------------------------------------------------
def cmd_sparse_bench():
    """The largest layer of the baseline, fc1 (6272 -> 150, 91% of all weights), pruned by
    magnitude to several sparsities and executed four ways on 1 thread:
    - dense_linear: F.linear, the path the pruned model actually runs (oneDNN on this VM),
    - dense_matmul: plain float32 matrix product W @ x^T,
    - sparse_coo:   torch.sparse.mm with W in COO format,
    - sparse_csr:   W in CSR format @ x^T.
    Same protocol as the latency measurement (5 interleaved rounds). max_abs_err is the largest
    difference from a float64 reference."""
    set_seeds()
    torch.set_num_threads(1)
    w_full = load_final("baseline").fc1.weight.detach()
    x_all = torch.randn(128, w_full.shape[1])
    rows = []
    for batch in (1, 128):
        x = x_all[:batch]
        xt = x.t().contiguous()
        for s in (0.0, 0.5, 0.75, 0.9, 0.95, 0.99):
            k = int(round(s * w_full.numel()))
            w = w_full.clone().flatten()
            w[torch.argsort(w.abs(), stable=True)[:k]] = 0
            w = w.view_as(w_full)
            coo, csr = w.to_sparse(), w.to_sparse_csr()
            fns = {"dense_linear": lambda: F.linear(x, w),
                   "dense_matmul": lambda: (w @ xt).t(),
                   "sparse_coo": lambda: torch.sparse.mm(coo, xt).t(),
                   "sparse_csr": lambda: (csr @ xt).t()}
            ref = (x.double() @ w.double().t())
            errors = {n: float((fn().double() - ref).abs().max()) for n, fn in fns.items()}
            times = {n: [] for n in fns}
            for _ in range(REPETITIONS):
                for n, fn in fns.items():
                    times[n].append(time_once(lambda _x: fn(), None, RUNS[batch] * 2, WARMUP[batch]))
            dense_ms = statistics.median(times["dense_linear"])
            for n, t in times.items():
                rows.append({"batch": batch, "sparsity": s, "kernel": n,
                             "median_ms": round(statistics.median(t), 4),
                             "speedup_vs_dense_linear": round(dense_ms / statistics.median(t), 3),
                             "max_abs_err": f"{errors[n]:.2e}"})
                print(rows[-1])
    write_csv("sparse_kernel_bench.csv", rows)


def cmd_pool_check():
    """Why are the layer-wise models at 90-95 % a little faster although they run the same dense
    kernels? Time each layer of the forward pass separately (1 thread, batch 128) and the first
    max-pool on (a) the real activations, (b) the same values shuffled, (c) all zeros."""
    set_seeds()
    torch.set_num_threads(1)
    x = load_data()["test"][0][:128]
    rows = []
    for _ in range(REPETITIONS):
        for j in ("baseline", "global_s95", "layerwise_s90", "layerwise_s95"):
            m = load_final(j).eval()
            with torch.inference_mode():
                c1 = m.conv1(x)
                r1 = F.relu(c1)
                p1 = F.max_pool2d(r1, 2)
                shuffled = r1.flatten()[torch.randperm(r1.numel())].view_as(r1)
                zeros = torch.zeros_like(r1)
                dead = int((m.conv1.weight.flatten(1) == 0).all(1).sum())
                rows.append({
                    "model": j, "conv1_filters_all_zero": dead,
                    "share_zero_after_relu1": round(float((r1 == 0).float().mean()), 4),
                    "conv1_ms": time_once(lambda _x: m.conv1(x), None, RUNS[128], WARMUP[128]),
                    "conv2_ms": time_once(lambda _x: m.conv2(p1), None, RUNS[128], WARMUP[128]),
                    "maxpool1_real_ms": time_once(lambda _x: F.max_pool2d(r1, 2), None, RUNS[128], WARMUP[128]),
                    "maxpool1_shuffled_ms": time_once(lambda _x: F.max_pool2d(shuffled, 2), None, RUNS[128], WARMUP[128]),
                    "maxpool1_all_zero_ms": time_once(lambda _x: F.max_pool2d(zeros, 2), None, RUNS[128], WARMUP[128]),
                    "whole_model_ms": time_once(m, x, RUNS[128], WARMUP[128])})
    out = []
    for j in dict.fromkeys(r["model"] for r in rows):
        rs = [r for r in rows if r["model"] == j]
        out.append({k: (round(statistics.median(r[k] for r in rs), 3) if k.endswith("_ms") else rs[0][k])
                    for k in rs[0]})
        print(out[-1])
    write_csv("maxpool_data_dependence.csv", out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["sizes", "latency", "sparse_bench", "pool_check"])
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--batch", type=int, default=1, choices=[1, 128])
    p.add_argument("--only", nargs="*", default=None)
    a = p.parse_args()
    if a.cmd == "sizes":
        cmd_sizes()
    elif a.cmd == "latency":
        cmd_latency(a.threads, a.batch, a.only)
    elif a.cmd == "sparse_bench":
        cmd_sparse_bench()
    else:
        cmd_pool_check()


if __name__ == "__main__":
    main()
