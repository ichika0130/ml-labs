"""Build the deployment artifacts in lab10/model/ from the Lab 7 baseline (run once).

    python lab10/src/make_artifacts.py

model.pt          weights + architecture + normalisation constants + version + test accuracy
regression_set.npz  1,000 fixed Fashion-MNIST test images (uint8) and labels, drawn with seed 42
reference.npz     mean intensity of 5,000 training images (seed 42): drift reference
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
from torchvision import datasets

SRC = Path(__file__).resolve().parent
LAB = SRC.parent
REPO = LAB.parent
sys.path.insert(0, str(SRC))
from model_def import CNN  # noqa: E402

MEAN, STD = 0.2860, 0.3530          # Lab 3/6/7 normalisation
CKPT = REPO / "lab07" / "checkpoints" / "baseline_final.pt"


def main():
    out = LAB / "model"
    out.mkdir(exist_ok=True)
    ck = torch.load(CKPT, map_location="cpu")
    model = CNN(**ck["arch"])
    model.load_state_dict(ck["state_dict"])
    model.eval()

    test = datasets.FashionMNIST(root=REPO / "data", train=False, download=True)
    train = datasets.FashionMNIST(root=REPO / "data", train=True, download=True)
    with torch.no_grad():                                   # batches of 1,000 to stay within memory
        x = ((test.data.float() / 255 - MEAN) / STD).unsqueeze(1)
        pred = torch.cat([model(x[i:i + 1000]).argmax(1) for i in range(0, len(x), 1000)])
        acc = float((pred == test.targets).float().mean())
    print(f"full test accuracy {acc:.4f}")

    rng = np.random.default_rng(42)
    idx = np.sort(rng.choice(len(test), 1000, replace=False))
    np.savez_compressed(out / "regression_set.npz", images=test.data.numpy()[idx],
                        labels=test.targets.numpy()[idx], indices=idx)
    tidx = rng.choice(len(train), 5000, replace=False)
    ref = (train.data.numpy()[tidx].astype(np.float32) / 255).mean(axis=(1, 2))
    np.savez_compressed(out / "reference.npz", input_mean=ref, indices=tidx)

    digest = hashlib.sha256(CKPT.read_bytes()).hexdigest()[:12]
    torch.save({"arch": ck["arch"], "state_dict": model.state_dict(), "mean": MEAN, "std": STD,
                "version": f"lab7-baseline-{digest}", "test_accuracy": round(acc, 4),
                "source": "lab07/checkpoints/baseline_final.pt"}, out / "model.pt")
    print("written", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
