"""Task 1: quantize weight tensors by hand at 8, 4 and 2 bits, per tensor and per channel.

Symmetric quantization, zero-point 0:
    qmax  = 2^(bits-1) - 1            (127, 7, 1)
    scale = max|W| / qmax             (per tensor: one scale; per channel: one per output channel)
    q     = clamp(round(W / scale), -qmax, qmax)   -> stored as an integer
    W_hat = q * scale                 (map back)
Error: MSE = mean((W - W_hat)^2), plus SQNR = 10 log10(mean(W^2) / MSE).

-> results/manual_quant_error.csv     error per tensor, bits and granularity
-> results/manual_quant_accuracy.csv  test accuracy when the weights are replaced by W_hat
-> results/manual_quant.png
"""
import copy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from shared import RESULTS_DIR, evaluate, load_fp32, write_csv

BITS = (8, 4, 2)
TENSORS = ("conv2", "fc1")          # main tensor: conv2 (64 x 32 x 3 x 3); fc1 for comparison
LAYERS = ("conv1", "conv2", "conv3", "fc1", "fc2")


def quantize(w, bits, per_channel):
    """Returns (q as int tensor, scale tensor broadcastable to w)."""
    qmax = 2 ** (bits - 1) - 1
    if per_channel:
        max_abs = w.abs().flatten(1).max(dim=1).values.view(-1, *[1] * (w.dim() - 1))
    else:
        max_abs = w.abs().max()
    scale = max_abs / qmax
    q = torch.clamp(torch.round(w / scale), -qmax, qmax).to(torch.int8)
    return q, scale


def dequantize(q, scale):
    return q.float() * scale


def error_row(name, w, bits, per_channel):
    q, scale = quantize(w, bits, per_channel)
    w_hat = dequantize(q, scale)
    mse = torch.mean((w - w_hat) ** 2).item()
    return {"tensor": name, "shape": "x".join(map(str, w.shape)), "bits": bits,
            "granularity": "per-channel" if per_channel else "per-tensor",
            "scale": f"{scale.item():.3e}" if not per_channel else
                     f"{scale.min().item():.3e}..{scale.max().item():.3e}",
            "mse": f"{mse:.3e}", "sqnr_db": round(10 * torch.log10(torch.mean(w ** 2) / mse).item(), 2),
            "max_abs_err": f"{(w - w_hat).abs().max().item():.3e}",
            "levels_used": int(torch.unique(q).numel()),
            "share_mapped_to_0": round((q == 0).float().mean().item(), 4)}


def check_against_torch(w):
    """The hand-made int8 per-tensor result must equal torch.quantize_per_tensor with the same
    scale and zero-point 0 (both round half to even)."""
    q, scale = quantize(w, 8, False)
    ref = torch.quantize_per_tensor(w, scale.item(), 0, torch.qint8).int_repr()
    return int((q != ref).sum())


@torch.no_grad()
def accuracy_rows(model):
    """Replace weights by their quantized-and-restored version, then measure test accuracy:
    (a) only conv2, (b) all conv and linear layers. Activations stay FP32 (weight-only)."""
    rows = [{"weights_quantized": "none (FP32)", "bits": 32, "granularity": "-",
             "test_acc": evaluate(model, "test")[0]}]
    for which, layers in (("conv2 only", ("conv2",)), ("all layers", LAYERS)):
        for bits in BITS:
            for per_channel in (False, True):
                m = copy.deepcopy(model)
                for layer in layers:
                    w = getattr(m, layer).weight
                    w.copy_(dequantize(*quantize(w, bits, per_channel)))
                rows.append({"weights_quantized": which, "bits": bits,
                             "granularity": "per-channel" if per_channel else "per-tensor",
                             "test_acc": evaluate(m, "test")[0]})
    return rows


def plot(model, err_rows):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    # (a) MSE vs bits
    for tensor, color in zip(TENSORS, ("tab:blue", "tab:orange")):
        for gran, style in (("per-tensor", "-"), ("per-channel", "--")):
            rs = [r for r in err_rows if r["tensor"] == tensor and r["granularity"] == gran]
            axes[0].plot([r["bits"] for r in rs], [float(r["mse"]) for r in rs], style, marker="o",
                         color=color, label=f"{tensor}, {gran}")
    axes[0].set_yscale("log")
    axes[0].set_xticks(BITS)
    axes[0].set_xlabel("bits")
    axes[0].set_ylabel("MSE (log)")
    axes[0].set_title("(a) quantization error")
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.3)
    # (b) per-channel max|W| of conv2: why one scale does not fit all channels
    w = model.conv2.weight.detach()
    ch_max = w.abs().flatten(1).max(dim=1).values
    axes[1].bar(range(len(ch_max)), ch_max.numpy(), color="tab:blue")
    axes[1].axhline(w.abs().max().item(), color="red", linestyle="--", label="per-tensor max|W|")
    axes[1].set_xlabel("conv2 output channel")
    axes[1].set_ylabel("max |W| in the channel")
    axes[1].set_title("(b) conv2: range per output channel")
    axes[1].legend(fontsize=7)
    # (c) histogram with the 4-bit per-tensor grid
    q, scale = quantize(w, 4, False)
    axes[2].hist(w.flatten().numpy(), bins=120, color="grey")
    for level in range(-7, 8):
        axes[2].axvline(level * scale.item(), color="red", linewidth=0.6)
    axes[2].set_xlabel("weight value")
    axes[2].set_ylabel("count")
    axes[2].set_title("(c) conv2 weights, 4-bit per-tensor levels")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "manual_quant.png", dpi=150)
    plt.close(fig)


def main():
    model = load_fp32("baseline")
    err_rows = []
    for tensor in TENSORS:
        w = getattr(model, tensor).weight.detach()
        for bits in BITS:
            for per_channel in (False, True):
                err_rows.append(error_row(tensor, w, bits, per_channel))
                print(err_rows[-1])
    write_csv("manual_quant_error.csv", err_rows)
    for tensor in TENSORS:
        print(f"int8 per-tensor {tensor}: {check_against_torch(getattr(model, tensor).weight.detach())} "
              "values differ from torch.quantize_per_tensor")
    acc_rows = accuracy_rows(model)
    for r in acc_rows:
        print(r)
    write_csv("manual_quant_accuracy.csv", acc_rows)
    plot(model, err_rows)


if __name__ == "__main__":
    main()
