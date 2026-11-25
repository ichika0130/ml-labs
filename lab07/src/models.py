"""The CNN family used in Lab 7.

conv3x3(1 -> c1) -> ReLU -> maxpool -> conv3x3(c1 -> c2) -> ReLU -> maxpool
-> conv3x3(c2 -> c3) -> ReLU -> flatten (c3 x 7 x 7) -> Linear(-> hidden) -> ReLU -> Linear(-> 10)

Teacher / oversized baseline: c = (32, 64, 128), hidden 150  -> 1,035,132 parameters.
Student:                      c = (16, 32, 32),  hidden 56   ->   102,482 parameters.
Structured pruning produces the same family with fewer channels, so a pruned model is a
genuinely smaller dense network.
"""
import torch
import torch.nn.functional as F
from torch import nn

TEACHER = {"c1": 32, "c2": 64, "c3": 128, "hidden": 150}
STUDENT = {"c1": 16, "c2": 32, "c3": 32, "hidden": 56}
PRUNABLE = ("conv1", "conv2", "conv3", "fc1", "fc2")   # layers whose weights can be pruned


class CNN(nn.Module):
    def __init__(self, c1, c2, c3, hidden):
        super().__init__()
        self.arch = {"c1": c1, "c2": c2, "c3": c3, "hidden": hidden}
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.conv3 = nn.Conv2d(c2, c3, 3, padding=1)
        self.fc1 = nn.Linear(c3 * 7 * 7, hidden)
        self.fc2 = nn.Linear(hidden, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.relu(self.conv3(x))
        x = F.relu(self.fc1(torch.flatten(x, 1)))
        return self.fc2(x)


def build(arch: dict) -> CNN:
    return CNN(**arch)


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def n_nonzero(model) -> int:
    return sum(int((p != 0).sum()) for p in model.parameters())


# Output size (H = W) of each layer for a 28x28 input.
OUT_HW = {"conv1": 28, "conv2": 14, "conv3": 7}


def flops(model, count_nonzero: bool = False) -> int:
    """Forward FLOPs per image, 2 per multiply-accumulate, matrix products only (Lab 3 convention).
    count_nonzero=True counts only multiplications by non-zero weights, i.e. the work an ideal
    sparse kernel would do. Dense kernels always do the full count."""
    total = 0
    for name in PRUNABLE:
        w = getattr(model, name).weight
        macs_per_position = int((w != 0).sum()) if count_nonzero else w.numel()
        positions = OUT_HW[name] ** 2 if name in OUT_HW else 1
        total += 2 * macs_per_position * positions
    return total
