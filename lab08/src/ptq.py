"""Tasks 2, 3 and 5: post-training quantization of the Lab 7 models.

    python src/ptq.py variants          -> results/variants.csv (accuracy, size, sparsity)
    python src/ptq.py calibration       -> results/calibration_study.csv (task 3)
    python src/ptq.py latency --threads 1 --batch 1   (one setting per call)
                                        -> results/variant_latency.csv
    python src/ptq.py profile           -> results/static_quant_profile.csv

Variants: each of the 4 FP32 models from Lab 7 (baseline, pruned global 90%, pruned
structured 25%, distilled student) as FP32, dynamic int8 and static int8 = 12 variants.
Static quantization is calibrated on 500 random training images (seed 0).
"""
import argparse

import torch

from shared import (BASE_MODELS, ENGINE, build_variants, calibration_images, evaluate,
                    gzip_bytes, interleaved_latency, load_data, load_fp32, read_csv,
                    state_dict_bytes, static_quant, weight_zero_share, write_csv)
from common import MEAN, STD  # noqa: E402  (Lab 7 normalisation, on the path via shared)


@torch.no_grad()
def predictions(model):
    x = load_data()["test"][0]
    return torch.cat([model(x[i:i + 1000]).argmax(1) for i in range(0, len(x), 1000)])


def cmd_variants():
    rows = []
    fp32_pred = {}
    for name, model in build_variants().items():
        base = name.split("+")[0]
        kind = name.split("+")[1] if "+" in name else "fp32"
        acc = evaluate(model, "test")[0]
        pred = predictions(model)
        if kind == "fp32":
            fp32_pred[base] = pred
        rows.append({"variant": name, "base_model": base, "lab07_checkpoint": BASE_MODELS[base],
                     "quantization": kind, "backend": ENGINE if kind != "fp32" else "-",
                     "test_acc": acc,
                     "agreement_with_fp32": round((pred == fp32_pred[base]).float().mean().item(), 4),
                     "size_bytes": state_dict_bytes(model), "gzip_bytes": gzip_bytes(model),
                     "weight_zero_share": round(weight_zero_share(model), 4)})
        print(rows[-1])
    write_csv("variants.csv", rows)


def first_input_qparams(qmodel):
    """Scale and zero-point used to quantize the network input (the first quantize node)."""
    for attr in dir(qmodel):
        if attr.endswith("input_scale_0"):
            scale = float(getattr(qmodel, attr))
            zp = int(getattr(qmodel, attr.replace("scale", "zero_point")))
            return scale, zp
    return None, None


def cmd_calibration():
    """Same baseline, calibrated on different sets, with two activation observers."""
    data = load_data()
    x_train, y_train = data["train"]
    raw = x_train * STD + MEAN                  # undo the normalisation -> pixel values in [0, 1]
    g = torch.Generator().manual_seed(0)
    corrupted = calibration_images(500, 0).clone()
    corrupted[0] = corrupted[0] * 20            # one broken image with extreme values
    sets = {
        "real, 500 random train images (seed 0)": calibration_images(500, 0),
        "real, 500 random train images (seed 1)": calibration_images(500, 1),
        "real, 500 random train images (seed 2)": calibration_images(500, 2),
        "real, only 10 random train images": calibration_images(10, 0),
        "one class only: 500 sandals": x_train[y_train == 5][:500],
        "Gaussian noise N(0,1), 500": torch.randn(500, 1, 28, 28, generator=g),
        "real 500, one image corrupted (x20)": corrupted,
        "real images, not normalised (pipeline mismatch)": raw[torch.randperm(len(raw), generator=g)[:500]],
    }
    base = load_fp32("baseline")
    x_test = data["test"][0]
    rows = [{"calibration_set": "none (FP32 model)", "n_images": 0, "observer": "-",
             "input_scale": "", "input_zero_point": "",
             "input_range_covered": f"test inputs: [{x_test.min().item():.2f}, {x_test.max().item():.2f}]",
             "test_acc": evaluate(base, "test")[0]}]
    for label, calib in sets.items():
        for observer in ("histogram", "minmax"):
            q = static_quant(base, calib, observer)
            scale, zp = first_input_qparams(q)
            rows.append({"calibration_set": label, "n_images": len(calib), "observer": observer,
                         "input_scale": round(scale, 5), "input_zero_point": zp,
                         "input_range_covered": f"[{scale * (0 - zp):.2f}, {scale * (255 - zp):.2f}]",
                         "test_acc": evaluate(q, "test")[0]})
            print(rows[-1])
    write_csv("calibration_study.csv", rows)


def cmd_latency(threads, batch):
    torch.set_num_threads(threads)
    x = load_data()["test"][0][:batch]
    variants = build_variants()
    res = interleaved_latency({n: (lambda m=m: m(x)) for n, m in variants.items()}, batch)
    setting = f"{threads}t_b{batch}"
    rows = [r for r in read_csv("variant_latency.csv") if r["setting"] != setting]
    for n, (med, lo, hi) in res.items():
        rows.append({"setting": setting, "threads": threads, "batch": batch, "variant": n,
                     "median_ms": round(med, 4), "min_rep_ms": round(lo, 4), "max_rep_ms": round(hi, 4)})
        print(rows[-1])
    write_csv("variant_latency.csv", rows)


def cmd_profile():
    """Where does the time go? torch.profiler, 1 thread, batch 1 and 128, FP32 vs static int8
    of the baseline and the student: self CPU time per operator, averaged per forward pass."""
    from torch.profiler import ProfilerActivity, profile
    torch.set_num_threads(1)
    x_all = load_data()["test"][0][:128]
    variants = build_variants(["baseline", "baseline+static", "distilled", "distilled+static"])
    rows = []
    for batch, n in ((1, 200), (128, 20)):
        x = x_all[:batch]
        for name, m in variants.items():
            with torch.inference_mode():
                for _ in range(5):
                    m(x)
                with profile(activities=[ProfilerActivity.CPU]) as prof:
                    for _ in range(n):
                        m(x)
            total = sum(e.self_cpu_time_total for e in prof.key_averages())
            for e in sorted(prof.key_averages(), key=lambda e: -e.self_cpu_time_total)[:8]:
                rows.append({"batch": batch, "variant": name, "op": e.key,
                             "self_cpu_ms_per_forward": round(e.self_cpu_time_total / n / 1e3, 4),
                             "share": round(e.self_cpu_time_total / total, 3)})
                print(rows[-1])
    write_csv("static_quant_profile.csv", rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["variants", "calibration", "latency", "profile"])
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--batch", type=int, default=1, choices=[1, 128])
    a = p.parse_args()
    print(f"quantization backend: {ENGINE}")
    if a.cmd == "variants":
        cmd_variants()
    elif a.cmd == "calibration":
        cmd_calibration()
    elif a.cmd == "profile":
        cmd_profile()
    else:
        cmd_latency(a.threads, a.batch)


if __name__ == "__main__":
    main()
