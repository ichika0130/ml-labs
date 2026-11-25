"""Tables and plots for the report, built only from results/jobs/*.json and the CSVs of measure.py.

    python src/summarize.py
    -> results/pruning_results.csv, results/global_layer_sparsity.csv, results/sparsity_curves.png
       results/distillation_results.csv, results/distillation_curves.png
       results/summary_table.csv (task 5)
"""
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS_DIR, logits, read_json
from jobs import FILTER_RATIOS, JOB_DIR, SPARSITIES, STUDENT_SEEDS, load_final
from measure import read_csv, write_csv


def job(job_id):
    return read_json(JOB_DIR / f"{job_id}.json")


def pruning():
    base = job("baseline")
    rows = [{"method": "none (baseline)", "target": 0.0, "weight_sparsity": base["weight_sparsity"],
             "params": base["params"], "nonzero_params": base["nonzero_params"],
             "acc_before_finetune": base["test_acc"], "acc_after_finetune": base["test_acc"],
             "job": "baseline"}]
    ids = [("unstructured_s00", "fine-tune only (control)", 0.0)]
    ids += [(f"global_s{round(s * 100):02d}", "global unstructured", s) for s in SPARSITIES]
    ids += [(f"layerwise_s{round(s * 100):02d}", "layer-wise unstructured", s) for s in SPARSITIES]
    ids += [(f"structured_r{round(r * 100):02d}", "structured (filters)", r) for r in FILTER_RATIOS]
    for jid, method, target in ids:
        j = job(jid)
        removed = 1 - j["params"] / base["params"]          # structured: weights physically gone
        rows.append({"method": method, "target": target,
                     "weight_sparsity": round(removed if method.startswith("structured")
                                              else j["weight_sparsity"], 4),
                     "params": j["params"], "nonzero_params": j["nonzero_params"],
                     "acc_before_finetune": j["before_finetune_test_acc"],
                     "acc_after_finetune": j["test_acc"], "job": jid})
    write_csv("pruning_results.csv", rows)

    # how global pruning distributes sparsity over the layers
    lrows = []
    for s in SPARSITIES:
        j = job(f"global_s{round(s * 100):02d}")
        lrows.append({"global_target": s, **j["layer_sparsity"]})
    write_csv("global_layer_sparsity.csv", lrows)

    # plot: accuracy vs fraction of weights removed; left one-shot, right after fine-tuning
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    styles = {"global unstructured": ("tab:blue", "o"), "layer-wise unstructured": ("tab:orange", "s"),
              "structured (filters)": ("tab:green", "^")}
    ctrl = next(r for r in rows if r["job"] == "unstructured_s00")
    for ax, key, title in ((axes[0], "acc_before_finetune", "(a) one-shot: pruned, no fine-tuning"),
                           (axes[1], "acc_after_finetune", "(b) after 3 epochs of fine-tuning")):
        for method, (color, marker) in styles.items():
            pts = [r for r in rows if r["method"] == method]
            start = rows[0] if key == "acc_before_finetune" else ctrl
            pts = [start] + pts
            ax.plot([100 * r["weight_sparsity"] for r in pts], [100 * r[key] for r in pts],
                    color=color, marker=marker, label=method)
        ax.axhline(100 * base["test_acc"], color="grey", linestyle=":", label="dense baseline")
        if key == "acc_after_finetune":
            ax.axhline(100 * ctrl["acc_after_finetune"], color="black", linestyle="--", linewidth=0.8,
                       label="baseline + 3 epochs, no pruning (control)")
            ax.set_ylim(80, 94)
        ax.set_xlabel("weights removed (% of conv + linear weights)")
        ax.set_ylabel("test accuracy (%)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="lower left")
    fig.suptitle("Accuracy vs sparsity (Fashion-MNIST, 1.04M-parameter CNN)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "sparsity_curves.png", dpi=150)
    plt.close(fig)
    return rows


def distillation():
    """Accuracy, test loss and agreement with the teacher for each seed; plus curves."""
    teacher = load_final("baseline")
    t_pred = logits(teacher, "test").argmax(1)
    rows = []
    for kind in ("plain", "kd"):
        for s in STUDENT_SEEDS:
            jid = f"student_{kind}_seed{s}"
            j = job(jid)
            m = load_final(jid)
            out = logits(m, "test")
            pred = out.argmax(1)
            rows.append({"student": kind, "seed": s, "params": j["params"],
                         "test_acc": j["test_acc"], "test_loss": round(j["test_loss"], 4),
                         "best_val_acc": max(h["val_acc"] for h in j["history"]),
                         "agreement_with_teacher": (pred == t_pred).float().mean().item(),
                         "mean_confidence": round(out.softmax(1).max(1).values.mean().item(), 4),
                         "train_acc_last_epoch": j["history"][-1]["train_acc"],
                         "train_time_s": j["train_time_s"]})
    write_csv("distillation_results.csv", rows)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for kind, color in (("plain", "tab:orange"), ("kd", "tab:blue")):
        curves = [[h["val_acc"] for h in job(f"student_{kind}_seed{s}")["history"]] for s in STUDENT_SEEDS]
        ep = range(1, len(curves[0]) + 1)
        mean = [100 * statistics.mean(c[i] for c in curves) for i in range(len(curves[0]))]
        lo = [100 * min(c[i] for c in curves) for i in range(len(curves[0]))]
        hi = [100 * max(c[i] for c in curves) for i in range(len(curves[0]))]
        label = "student, CE only" if kind == "plain" else "student, distilled (T=4, alpha=0.5)"
        ax.plot(ep, mean, color=color, marker="o", label=f"{label} (mean of 3 seeds)")
        ax.fill_between(ep, lo, hi, color=color, alpha=0.2)
    tv = [100 * h["val_acc"] for h in job("baseline")["history"]]
    ax.plot(range(1, len(tv) + 1), tv, color="grey", linestyle=":", label="teacher (baseline)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation accuracy (%)")
    ax.set_title("Distillation: student with and without teacher")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "distillation_curves.png", dpi=150)
    plt.close(fig)
    return rows


def summary():
    """One row per model family for the task-5 table."""
    sizes = {r["model"]: r for r in read_csv("model_sizes.csv")}
    lat = {(r["setting"], r["model"]): float(r["median_ms"]) for r in read_csv("latency.csv")}
    picks = ["baseline", "unstructured_s00", "global_s90", "global_s95", "layerwise_s90",
             "structured_r10", "structured_r25", "structured_r50",
             "student_plain_seed1", "student_kd_seed1"]
    rows = []
    for jid in picks:
        j, sz = job(jid), sizes[jid]
        # training data passes: own epochs, plus the 10 baseline epochs a pruned model starts
        # from, plus for distillation the teacher's 10 epochs and one teacher inference pass
        own = len(j["history"])
        if jid.startswith("student_kd"):
            samples = (own + 10 + 1) * 55_000
        elif jid == "baseline" or jid.startswith("student"):
            samples = own * 55_000
        else:
            samples = (own + 10) * 55_000
        row = {"model": jid, "test_acc": j["test_acc"], "params": j["params"],
               "nonzero_params": j["nonzero_params"],
               "dense_MB": round(int(sz["dense_pt_bytes"]) / 1e6, 3),
               "csr_MB": round(int(sz["sparse_csr_pt_bytes"]) / 1e6, 3),
               "gzip_MB": round(int(sz["dense_pt_gzip_bytes"]) / 1e6, 3),
               "MFLOPs_executed": round(int(sz["flops_dense"]) / 1e6, 2),
               "MFLOPs_nonzero": round(int(sz["flops_nonzero_weights"]) / 1e6, 2),
               "training_samples_processed": samples,
               "train_time_s_own": j["train_time_s"]}
        for setting in ("1t_b1", "1t_b128", "4t_b1", "4t_b128"):
            row[f"lat_{setting}_ms"] = lat.get((setting, jid), "")
        # Energy proxy: no power counters inside the VM, so energy per image is taken as
        # proportional to busy CPU time on one core (1-thread latency, batch 128), relative to
        # the baseline. It is an estimate, not a measurement.
        row["energy_proxy_rel"] = round(lat[("1t_b128", jid)] / lat[("1t_b128", "baseline")], 3)
        rows.append(row)
    write_csv("summary_table.csv", rows)
    return rows


def main():
    for r in pruning():
        print(r)
    for r in distillation():
        print(r)
    if (RESULTS_DIR / "model_sizes.csv").exists():
        for r in summary():
            print(r)


if __name__ == "__main__":
    main()
