"""Task 4: export to ONNX, check numerical agreement, run in ONNX Runtime.

    python src/onnx_export.py export      -> checkpoints/<model>.onnx (+ _int8.onnx),
                                             results/onnx_validation.csv
    python src/onnx_export.py latency --threads 1 --batch 1
                                          -> results/onnx_latency.csv (PyTorch vs ONNX Runtime)

Export: torch.onnx.export, opset 17, dynamic batch dimension. Validation on all 10,000 test
images: largest absolute difference between ONNX Runtime and PyTorch logits (must be < 1e-4),
plus the difference of each from a float64 reference, and agreement of the predicted classes.
Extra variant: ONNX Runtime's own dynamic 8-bit quantization of the exported file.
"""
import argparse
import copy

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from shared import (BASE_MODELS, EXPORT_DIR, evaluate, interleaved_latency, load_data,
                    load_fp32, read_csv, write_csv)

TOLERANCE = 1e-4
OPSET = 17


def onnx_path(name, int8=False):
    return EXPORT_DIR / f"{name}{'_int8' if int8 else ''}.onnx"


def session(path, threads=None):
    so = ort.SessionOptions()
    if threads is not None:
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def ort_logits(sess, x, batch=1000):
    return np.concatenate([sess.run(None, {"input": x[i:i + batch].numpy()})[0]
                           for i in range(0, len(x), batch)])


@torch.no_grad()
def torch_logits(model, x, batch=1000):
    return torch.cat([model(x[i:i + batch]) for i in range(0, len(x), batch)]).numpy()


def cmd_export():
    EXPORT_DIR.mkdir(exist_ok=True)
    x, y = load_data()["test"]
    y = y.numpy()
    rows = []
    for name in BASE_MODELS:
        model = load_fp32(name)
        path = onnx_path(name)
        torch.onnx.export(model, x[:1], str(path), input_names=["input"], output_names=["logits"],
                          dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                          opset_version=OPSET)
        onnx.checker.check_model(onnx.load(str(path)))
        # uint8 weights: ORT's CPU kernel for dynamically quantized convolutions (ConvInteger)
        # has no int8-weight implementation, so QInt8 fails to load.
        quantize_dynamic(str(path), str(onnx_path(name, int8=True)), weight_type=QuantType.QUInt8)

        pt = torch_logits(model, x)
        with torch.backends.mkldnn.flags(enabled=False):     # plain float32 kernels
            pt_plain = torch_logits(model, x)
        ref64 = torch_logits(copy.deepcopy(model).double(), x.double())
        onx = ort_logits(session(path), x)
        onx8 = ort_logits(session(onnx_path(name, int8=True)), x)
        diff = float(np.abs(onx - pt).max())
        rows.append({
            "model": name, "onnx_file_bytes": path.stat().st_size,
            "onnx_int8_file_bytes": onnx_path(name, int8=True).stat().st_size,
            "max_abs_diff_ort_vs_torch": f"{diff:.2e}",
            "mean_abs_diff_ort_vs_torch": f"{float(np.abs(onx - pt).mean()):.2e}",
            "max_abs_diff_ort_vs_torch_plain_fp32": f"{float(np.abs(onx - pt_plain).max()):.2e}",
            "max_abs_diff_torch_vs_fp64": f"{float(np.abs(pt - ref64).max()):.2e}",
            "max_abs_diff_ort_vs_fp64": f"{float(np.abs(onx - ref64).max()):.2e}",
            "max_abs_logit": round(float(np.abs(pt).max()), 2),
            "within_1e-4": diff < TOLERANCE,
            "same_predicted_class": float((onx.argmax(1) == pt.argmax(1)).mean()),
            "test_acc_torch": evaluate(model, "test")[0],
            "test_acc_ort": float((onx.argmax(1) == y).mean()),
            "test_acc_ort_int8": float((onx8.argmax(1) == y).mean()),
            "max_abs_diff_ort_int8_vs_torch": f"{float(np.abs(onx8 - pt).max()):.2e}"})
        print(rows[-1])
    write_csv("onnx_validation.csv", rows)


def cmd_latency(threads, batch):
    torch.set_num_threads(threads)
    x = load_data()["test"][0][:batch]
    xn = x.numpy()
    fns = {}
    for name in BASE_MODELS:
        model = load_fp32(name)
        s32, s8 = session(onnx_path(name), threads), session(onnx_path(name, True), threads)
        fns[f"{name} | PyTorch FP32"] = lambda m=model: m(x)
        fns[f"{name} | ONNX Runtime FP32"] = lambda s=s32: s.run(None, {"input": xn})
        fns[f"{name} | ONNX Runtime int8 (dynamic)"] = lambda s=s8: s.run(None, {"input": xn})
    res = interleaved_latency(fns, batch)
    setting = f"{threads}t_b{batch}"
    rows = [r for r in read_csv("onnx_latency.csv") if r["setting"] != setting]
    for n, (med, lo, hi) in res.items():
        model, runtime = n.split(" | ")
        rows.append({"setting": setting, "threads": threads, "batch": batch, "model": model,
                     "runtime": runtime, "median_ms": round(med, 4), "min_rep_ms": round(lo, 4),
                     "max_rep_ms": round(hi, 4)})
        print(rows[-1])
    write_csv("onnx_latency.csv", rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["export", "latency"])
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--batch", type=int, default=1, choices=[1, 128])
    a = p.parse_args()
    print(f"onnx {onnx.__version__}, onnxruntime {ort.__version__}")
    if a.cmd == "export":
        cmd_export()
    else:
        cmd_latency(a.threads, a.batch)


if __name__ == "__main__":
    main()
