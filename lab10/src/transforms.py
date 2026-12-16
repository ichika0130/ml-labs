"""Input shifts used to simulate drift (images in [0, 1], shape (N, 28, 28))."""
import numpy as np


def brighten(x, delta):
    return np.clip(x + delta, 0.0, 1.0)


def contrast(x, factor):
    return np.clip(x * factor, 0.0, 1.0)


def rotate90(x):
    return np.rot90(x, k=1, axes=(1, 2)).copy()


def flip_vertical(x):
    return x[:, ::-1, :].copy()


SHIFTS = {
    "none": lambda x: x,
    "brightness +0.02": lambda x: brighten(x, 0.02),
    "brightness +0.05": lambda x: brighten(x, 0.05),
    "brightness +0.10": lambda x: brighten(x, 0.10),
    "brightness +0.20": lambda x: brighten(x, 0.20),
    "contrast x0.8": lambda x: contrast(x, 0.8),
    "contrast x0.6": lambda x: contrast(x, 0.6),
    "rotated 90 degrees": rotate90,
    "upside down": flip_vertical,
}
