"""Shared helpers for Lab 8.

The data split, CNN family and trained weights come from Lab 7: lab07/src is put on the import
path and the models are loaded from lab07/checkpoints (run lab07/src/run_all.sh first if that
folder is empty; it is git-ignored).
"""
import copy
import csv
import gzip
import io
import os
import statistics
import sys
import time
from pathlib import Path

import torch
from torch import nn

LAB_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = LAB_DIR.parent
RESULTS_DIR = LAB_DIR / "results"
# ONNX files (git-ignored, rebuilt by onnx_export.py). LAB08_EXPORT_DIR can move them elsewhere
# (needed in the VM, whose shared folder does not allow the temporary-file deletes of ORT).
EXPORT_DIR = Path(os.environ.get("LAB08_EXPORT_DIR", LAB_DIR / "checkpoints"))
sys.path.insert(0, str(REPO_DIR / "lab07" / "src"))

from common import evaluate, load_data, set_seeds  # noqa: E402  (Lab 7)
from jobs import load_final  # noqa: E402  (Lab 7)

# The four FP32 models from Lab 7 that are combined with quantization.
BASE_MODELS = {
    "baseline": "baseline",                       # 1.04M-parameter CNN
    "pruned_global90": "global_s90",              # 90% of weights zero (unstructured, global)
    "pruned_structured25": "structured_r25",      # 25% of filters removed (smaller dense CNN)
    "distilled": "student_kd_seed1",              # 102k-parameter student trained with the teacher
}

# Quantization backend: qnnpack is the ARM backend (Apple Silicon / this ARM VM), fbgemm the x86 one.
ENGINE = "qnnpack" if "qnnpack" in torch.backends.quantized.supported_engines else "fbgemm"
torch.backends.quantized.engine = ENGINE

CALIB_SIZE = 500
CALIB_SEED = 0
REPETITIONS = 5
RUNS = {1: 100, 128: 15}
WARMUP = {1: 10, 128: 3}


def load_fp32(name: str):
    return load_final(BASE_MODELS[name]).eval()


def calibration_images(n: int = CALIB_SIZE, seed: int = CALIB_SEED):
    """n random images from the 55k training split (never validation or test)."""
    x = load_data()["train"][0]
    idx = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))[:n]
    return x[idx]


def dynamic_quant(model):
    """Post-training dynamic quantization: Linear weights stored as int8; activations are
    quantized on the fly from their range in each call. PyTorch only supports Linear/RNN layers
    here, so the conv layers stay FP32."""
    return torch.ao.quantization.quantize_dynamic(copy.deepcopy(model), {nn.Linear}, dtype=torch.qint8)


def static_quant(model, calib, observer: str = "histogram"):
    """Post-training static quantization (FX graph mode): insert observers, run the
    calibration images through the model to record activation ranges, then convert weights
    and activations to int8. FX mode is used because the model applies ReLU and max-pool as
    functions, which eager mode cannot quantize.

    observer='histogram': the backend's default qconfig (activations: HistogramObserver, which
                          picks the range that minimises the quantization error of the observed
                          histogram; weights: int8 symmetric per tensor).
    observer='minmax':    activations use the plain min/max of everything observed."""
    from torch.ao.quantization import (MinMaxObserver, QConfig, default_weight_observer,
                                       get_default_qconfig_mapping)
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
    mapping = get_default_qconfig_mapping(ENGINE)
    if observer == "minmax":
        mapping = mapping.set_global(QConfig(
            activation=MinMaxObserver.with_args(dtype=torch.quint8, qscheme=torch.per_tensor_affine),
            weight=default_weight_observer))
    prepared = prepare_fx(copy.deepcopy(model).eval(), mapping, (calib[:1],))
    with torch.inference_mode():
        for i in range(0, len(calib), 100):
            prepared(calib[i:i + 100])
    return convert_fx(prepared)


def build_variants(names=None):
    """All model variants of task 5: each Lab 7 model as FP32, dynamic int8 and static int8."""
    calib = calibration_images()
    out = {}
    for base in BASE_MODELS:
        fp32 = load_fp32(base)
        for kind, make in (("fp32", lambda m: m), ("dynamic", dynamic_quant),
                           ("static", lambda m: static_quant(m, calib))):
            key = f"{base}+{kind}" if kind != "fp32" else base
            if names is None or key in names:
                out[key] = make(fp32).eval()
    return out


# ---- measurements ----------------------------------------------------------------------------
def state_dict_bytes(model) -> int:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell()


def gzip_bytes(model) -> int:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return len(gzip.compress(buf.getvalue(), compresslevel=9))


def weight_zero_share(model) -> float:
    """Share of exact zeros among conv/linear weights; for quantized layers the int8 values."""
    zeros = total = 0
    for m in model.modules():
        w = None
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            w = m.weight.detach()
        elif hasattr(m, "weight") and callable(m.weight):           # quantized modules
            w = m.weight().int_repr()
        if w is not None:
            zeros += int((w == 0).sum())
            total += w.numel()
    return zeros / total


def time_once(fn, runs, warmup):
    with torch.inference_mode():
        for _ in range(warmup):
            fn()
        ts = []
        for _ in range(runs):
            t0 = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1e3


def interleaved_latency(fns: dict, batch: int):
    """fns: name -> zero-argument callable. REPETITIONS rounds over all of them (so a slow
    phase of the machine hits every variant equally); returns name -> (median, min, max) in ms
    of the per-round medians."""
    reps = {n: [] for n in fns}
    for _ in range(REPETITIONS):
        for n, fn in fns.items():
            reps[n].append(time_once(fn, RUNS[batch], WARMUP[batch]))
    return {n: (statistics.median(r), min(r), max(r)) for n, r in reps.items()}


# ---- csv ---------------------------------------------------------------------------------------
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


__all__ = ["evaluate", "load_data", "set_seeds", "load_final"]
