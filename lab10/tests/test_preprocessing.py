"""Unit tests of the input contract and the preprocessing step."""
import numpy as np
import pytest
import torch

from preprocess import InputError, input_hash, summary_feature, to_tensor, validate


def test_valid_image_passes_and_is_float32():
    arr = validate(np.full((28, 28), 0.5).tolist())
    assert arr.shape == (28, 28) and arr.dtype == np.float32


@pytest.mark.parametrize("shape", [(27, 28), (28, 27), (784,), (1, 28, 28), (0,)])
def test_wrong_shape_is_rejected(shape):
    with pytest.raises(InputError, match="shape"):
        validate(np.zeros(shape).tolist())


@pytest.mark.parametrize("bad", [-0.01, 1.01, 255.0])
def test_out_of_range_is_rejected(bad):
    img = np.zeros((28, 28))
    img[3, 4] = bad
    with pytest.raises(InputError, match=r"\[0, 1\]"):
        validate(img.tolist())


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_nan_and_inf_are_rejected(bad):
    img = np.zeros((28, 28))
    img[0, 0] = bad
    with pytest.raises(InputError, match="NaN"):
        validate(img.tolist())


def test_ragged_rows_are_rejected():
    rows = [[0.0] * 28 for _ in range(28)]
    rows[5] = [0.0] * 27
    with pytest.raises(InputError):
        validate(rows)


def test_standardisation_matches_training_pipeline():
    arr = np.linspace(0, 1, 784, dtype=np.float32).reshape(28, 28)
    t = to_tensor(arr, 0.2860, 0.3530)
    assert t.shape == (1, 1, 28, 28)
    expected = (torch.from_numpy(arr) - 0.2860) / 0.3530         # ToTensor() + Normalize()
    assert torch.allclose(t[0, 0], expected)


def test_hash_is_stable_and_distinguishes_inputs():
    a = np.zeros((28, 28), np.float32)
    b = a.copy()
    b[0, 0] = 0.1
    assert input_hash(a) == input_hash(a.copy()) != input_hash(b)


def test_summary_feature_is_mean_intensity():
    assert summary_feature(np.full((28, 28), 0.25, np.float32)) == pytest.approx(0.25)
