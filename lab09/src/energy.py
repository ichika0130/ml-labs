"""Task 6: energy and carbon estimate with CodeCarbon (offline tracker, country Poland).

    python src/energy.py   -> results/energy.csv, results/energy_codecarbon_raw.json

Training run: the Lab 7 baseline CNN trained for TRAIN_EPOCHS epochs with the Lab 7 settings
(Adam 1e-3, batch 128, 55k images, 4 threads). The full Lab 7 run had 10 epochs; it is shortened
here because one command in the VM may take at most 3 minutes, and the energy for 10 epochs is
extrapolated linearly (stated as such).
Inference run: the trained Lab 7 baseline classifies all 10,000 test images one by one (batch 1,
1 thread), as in the single-sample protocol.
"""
import logging
import sys
import time

import torch

from bench_common import REPO_DIR, env_info, load_data, load_fp32, write_csv, write_json

sys.path.insert(0, str(REPO_DIR / "lab07" / "src"))
from common import ce_loss, set_seeds, train_epoch  # noqa: E402  (Lab 7)
from models import TEACHER, build  # noqa: E402  (Lab 7)

TRAIN_EPOCHS = 4
FULL_EPOCHS = 10


def tracker(name):
    from codecarbon import OfflineEmissionsTracker
    return OfflineEmissionsTracker(country_iso_code="POL", project_name=name, measure_power_secs=1,
                                   save_to_file=False, log_level="error")


def summary(name, tr, emissions, seconds, extra):
    d = tr.final_emissions_data
    return {"run": name, "duration_s": round(seconds, 2), "energy_kWh": d.energy_consumed,
            "cpu_energy_kWh": d.cpu_energy, "ram_energy_kWh": d.ram_energy,
            "cpu_power_W": round(d.cpu_power, 2), "ram_power_W": round(d.ram_power, 2),
            "emissions_kgCO2eq": emissions, "carbon_intensity_g_per_kWh": round(emissions / d.energy_consumed * 1000, 1)
            if d.energy_consumed else "", "cpu_model_reported": d.cpu_model, "cpu_count_reported": d.cpu_count,
            "country": d.country_name, **extra}


def main():
    logging.getLogger("codecarbon").setLevel(logging.ERROR)
    env = env_info()
    rows, raw = [], {}

    # training
    torch.set_num_threads(4)
    set_seeds(42)
    load_data()
    model = build(TEACHER)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(42)
    tr = tracker("lab09-training")
    tr.start()
    t0 = time.perf_counter()
    for _ in range(TRAIN_EPOCHS):
        train_epoch(model, opt, gen, ce_loss)
    seconds = time.perf_counter() - t0
    em = tr.stop()
    rows.append(summary("training", tr, em, seconds, {"work": f"{TRAIN_EPOCHS} epochs x 55,000 images",
                                                      "threads": 4}))
    raw["training"] = vars(tr.final_emissions_data)
    print(rows[-1], flush=True)

    # inference
    torch.set_num_threads(1)
    model = load_fp32("baseline")
    x = load_data()["test"][0]
    tr = tracker("lab09-inference")
    tr.start()
    t0 = time.perf_counter()
    with torch.inference_mode():
        for i in range(len(x)):
            model(x[i:i + 1])
    seconds = time.perf_counter() - t0
    em = tr.stop()
    rows.append(summary("inference", tr, em, seconds, {"work": "10,000 test images, batch 1", "threads": 1}))
    raw["inference"] = vars(tr.final_emissions_data)
    print(rows[-1], flush=True)

    t, i = rows
    derived = {
        "training_energy_per_epoch_kWh": t["energy_kWh"] / TRAIN_EPOCHS,
        "training_full_10_epochs_kWh_extrapolated": t["energy_kWh"] / TRAIN_EPOCHS * FULL_EPOCHS,
        "training_full_10_epochs_gCO2eq_extrapolated": t["emissions_kgCO2eq"] / TRAIN_EPOCHS * FULL_EPOCHS * 1000,
        "inference_energy_per_image_J": i["energy_kWh"] * 3.6e6 / 10_000,
        "inference_gCO2eq_per_image": i["emissions_kgCO2eq"] * 1000 / 10_000,
        "images_equal_to_one_full_training": (t["energy_kWh"] / TRAIN_EPOCHS * FULL_EPOCHS) / (i["energy_kWh"] / 10_000),
    }
    write_csv("energy.csv", rows)
    write_json("energy_codecarbon_raw.json", {"env": env, "derived": derived, "raw": raw}, )
    print(derived)


if __name__ == "__main__":
    main()
