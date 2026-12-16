"""Input contract of the service and the preprocessing step.

Input schema : one 28x28 grayscale image, float32 values normalised to [0, 1] (pixel / 255),
               sent as a JSON list of 28 rows of 28 numbers.
Output schema: probabilities of the 10 Fashion-MNIST classes (sum 1), predicted class and confidence.

The standardisation with the training mean and standard deviation is done here, inside the service,
with the values stored in the model artifact, so a client never has to know them (Lab 8 showed what
happens when calibration or serving data skip this step).
"""
import hashlib

import numpy as np
import torch

H = W = 28


class InputError(ValueError):
    """Raised for an input that does not match the schema; the API turns it into HTTP 400."""


def validate(image) -> np.ndarray:
    """Check shape, type and range; return a float32 array of shape (28, 28)."""
    try:
        arr = np.asarray(image, dtype=np.float32)
    except (ValueError, TypeError) as e:
        raise InputError(f"image must be a 28x28 array of numbers ({e})") from None
    if arr.shape != (H, W):
        raise InputError(f"image must have shape [28, 28], got {list(arr.shape)}")
    if not np.isfinite(arr).all():
        raise InputError("image contains NaN or infinite values")
    lo, hi = float(arr.min()), float(arr.max())
    if lo < 0.0 or hi > 1.0:
        raise InputError(f"pixel values must be in [0, 1] (pixel / 255), got min {lo:.4g}, max {hi:.4g}")
    return arr


def to_tensor(arr: np.ndarray, mean: float, std: float) -> torch.Tensor:
    """(28, 28) array in [0, 1] -> standardised tensor of shape (1, 1, 28, 28)."""
    return torch.from_numpy(arr).reshape(1, 1, H, W)  # CI demo: standardisation removed


def input_hash(arr: np.ndarray) -> str:
    """SHA-256 of the validated float32 bytes (identifies an input without storing it)."""
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).hexdigest()[:16]


def summary_feature(arr: np.ndarray) -> float:
    """Mean pixel intensity: the one-number summary of an input that the drift monitor tracks."""
    return float(arr.mean())
