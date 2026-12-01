"""Task 5: one table of all variants and the accuracy-vs-latency / accuracy-vs-size plots.
Built only from the CSVs written by ptq.py and onnx_export.py.

    python src/report_tables.py  -> results/variant_table.csv, results/variant_tradeoffs.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from shared import RESULTS_DIR, read_csv, write_csv

SETTINGS = ("1t_b1", "1t_b128", "4t_b1", "4t_b128")
COLORS = {"baseline": "tab:blue", "pruned_global90": "tab:orange",
          "pruned_structured25": "tab:green", "distilled": "tab:red"}
MARKERS = {"fp32": "o", "dynamic": "s", "static": "^", "onnx_fp32": "P", "onnx_int8": "X"}


def build_rows():
    lat = {(r["variant"], r["setting"]): float(r["median_ms"]) for r in read_csv("variant_latency.csv")}
    rows = []
    for v in read_csv("variants.csv"):
        rows.append({"variant": v["variant"], "base_model": v["base_model"], "runtime": "PyTorch",
                     "quantization": v["quantization"], "test_acc": float(v["test_acc"]),
                     "size_MB": round(int(v["size_bytes"]) / 1e6, 3),
                     "gzip_MB": round(int(v["gzip_bytes"]) / 1e6, 3),
                     **{f"lat_{s}_ms": lat[(v["variant"], s)] for s in SETTINGS}})
    # ONNX Runtime rows (FP32 export and ORT's own dynamic 8-bit quantization)
    olat = {(r["model"], r["runtime"], r["setting"]): float(r["median_ms"]) for r in read_csv("onnx_latency.csv")}
    for o in read_csv("onnx_validation.csv"):
        m = o["model"]
        for kind, runtime, acc, size in (
                ("onnx_fp32", "ONNX Runtime FP32", o["test_acc_ort"], o["onnx_file_bytes"]),
                ("onnx_int8", "ONNX Runtime int8 (dynamic)", o["test_acc_ort_int8"], o["onnx_int8_file_bytes"])):
            rows.append({"variant": f"{m}+{kind}", "base_model": m, "runtime": "ONNX Runtime",
                         "quantization": kind, "test_acc": float(acc),
                         "size_MB": round(int(size) / 1e6, 3), "gzip_MB": "",
                         **{f"lat_{s}_ms": olat[(m, runtime, s)] for s in SETTINGS}})
    return rows


def plot(rows):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for r in rows:
        for ax, x in ((axes[0], r["lat_1t_b1_ms"]), (axes[1], r["size_MB"])):
            ax.scatter(x, 100 * r["test_acc"], color=COLORS[r["base_model"]],
                       marker=MARKERS[r["quantization"]], s=60, edgecolor="black", linewidth=0.4)
    for ax, xlabel in ((axes[0], "latency, 1 thread, batch 1 (ms, log)"), (axes[1], "size on disk (MB, log)")):
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("test accuracy (%)")
        ax.grid(alpha=0.3, which="both")
    axes[0].set_title("(a) accuracy vs latency")
    axes[1].set_title("(b) accuracy vs size")
    handles = [plt.Line2D([], [], color=c, marker="o", linestyle="", label=n) for n, c in COLORS.items()]
    labels = {"fp32": "PyTorch FP32", "dynamic": "PyTorch dynamic int8", "static": "PyTorch static int8",
              "onnx_fp32": "ONNX Runtime FP32", "onnx_int8": "ONNX Runtime int8 (dynamic)"}
    handles += [plt.Line2D([], [], color="grey", marker=mk, linestyle="", label=labels[k])
                for k, mk in MARKERS.items()]
    axes[1].legend(handles=handles, fontsize=7, loc="lower right")
    fig.suptitle("Lab 8: model variants (Fashion-MNIST, ARM VM, qnnpack)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "variant_tradeoffs.png", dpi=150)
    plt.close(fig)


def main():
    rows = build_rows()
    write_csv("variant_table.csv", rows)
    for r in rows:
        print(r)
    plot(rows)


if __name__ == "__main__":
    main()
