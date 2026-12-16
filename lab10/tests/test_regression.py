"""Regression test: accuracy on 1,000 fixed test images must not fall below the Lab 8 accuracy
of this model (0.9231) minus 0.02. Runs through the API, so preprocessing is included."""
import numpy as np

LAB8_ACCURACY = 0.9231
THRESHOLD = LAB8_ACCURACY - 0.02          # 0.9031


def test_accuracy_on_fixed_set(client, regression_set):
    x, y = regression_set
    assert len(x) == 1000
    preds = np.array([client.post("/predict", json={"image": img.tolist()}).json()["prediction"] for img in x])
    acc = float((preds == y).mean())
    print(f"regression accuracy {acc:.4f} (threshold {THRESHOLD:.4f})")
    assert acc >= THRESHOLD, f"accuracy {acc:.4f} < threshold {THRESHOLD:.4f}"
