"""Shared helpers for Lab 7: paths, seeding, Fashion-MNIST in memory, training and evaluation."""
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision import datasets

SEED = 42
BATCH_SIZE = 128
LAB_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = LAB_DIR.parent
DATA_DIR = REPO_DIR / "data"
RESULTS_DIR = LAB_DIR / "results"
CKPT_DIR = LAB_DIR / "checkpoints"          # git-ignored
MEAN, STD = 0.2860, 0.3530                  # same normalisation as Labs 3 and 6

_DATA = None


def set_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_data():
    """55k train / 5k validation / official 10k test, the same split as Labs 3 and 6
    (random_split of the 60k training set with seed 42).

    The images are kept in memory as normalised float tensors. This gives exactly the values of
    ToTensor() + Normalize(), but removes the per-image transform cost that took about a third
    of the training time in Lab 6."""
    global _DATA
    if _DATA is None:
        full = datasets.FashionMNIST(root=DATA_DIR, train=True, download=True)
        test = datasets.FashionMNIST(root=DATA_DIR, train=False, download=True)

        def prep(ds):
            return ((ds.data.float() / 255 - MEAN) / STD).unsqueeze(1), ds.targets.clone()

        x, y = prep(full)
        xt, yt = prep(test)
        tr, va = random_split(range(60_000), [55_000, 5_000],
                              generator=torch.Generator().manual_seed(SEED))
        it, iv = torch.tensor(tr.indices), torch.tensor(va.indices)
        _DATA = {"train": (x[it], y[it]), "val": (x[iv], y[iv]), "test": (xt, yt)}
    return _DATA


@torch.no_grad()
def evaluate(model, split: str, batch: int = 1000):
    """Accuracy and mean cross-entropy on 'train', 'val' or 'test'."""
    x, y = load_data()[split]
    model.eval()
    correct, loss = 0, 0.0
    for i in range(0, len(x), batch):
        out = model(x[i:i + batch])
        loss += F.cross_entropy(out, y[i:i + batch], reduction="sum").item()
        correct += (out.argmax(1) == y[i:i + batch]).sum().item()
    return correct / len(x), loss / len(x)


@torch.no_grad()
def logits(model, split: str, batch: int = 1000):
    x, _ = load_data()[split]
    model.eval()
    return torch.cat([model(x[i:i + batch]) for i in range(0, len(x), batch)])


def train_epoch(model, opt, gen, loss_fn, after_step=None):
    """One pass over the 55k training images in an order drawn from `gen`.
    loss_fn(outputs, labels, idx) receives the batch indices so it can look up teacher logits.
    after_step() runs after every optimizer step (used to keep pruned weights at zero)."""
    x, y = load_data()["train"]
    model.train()
    perm = torch.randperm(len(x), generator=gen)
    loss_sum, correct = 0.0, 0
    for i in range(0, len(x), BATCH_SIZE):
        idx = perm[i:i + BATCH_SIZE]
        out = model(x[idx])
        loss = loss_fn(out, y[idx], idx)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if after_step is not None:
            after_step()
        loss_sum += loss.item() * len(idx)
        correct += (out.argmax(1) == y[idx]).sum().item()
    return loss_sum / len(x), correct / len(x)


def ce_loss(out, y, idx):
    return F.cross_entropy(out, y)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")


def read_json(path: Path):
    return json.loads(path.read_text())
