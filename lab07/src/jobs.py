"""Every training run of Lab 7 (tasks 1, 2 and 4) as a list of jobs.

    python src/jobs.py                 # run all unfinished jobs
    python src/jobs.py --budget 150    # stop before an epoch that would not finish within 150 s

A job saves its full state after every epoch and writes results/jobs/<id>.json when it is
done, so an interrupted run continues where it stopped (the VM shell used for this lab kills
commands after 3 minutes, hence --budget). Final weights go to checkpoints/<id>_final.pt.

Jobs
- baseline:            oversized CNN (1.04M parameters), 10 epochs, Adam lr 1e-3.
- student_plain_seedS: 102k-parameter CNN, cross-entropy only, 10 epochs, seeds 1-3.
- student_kd_seedS:    same student, same seed (same initial weights and batch order),
                       alpha * CE + (1 - alpha) * T^2 * KL, T = 4, alpha = 0.5.
- unstructured_s00:    fine-tune control: the baseline fine-tuned 3 more epochs, no pruning.
- global_sXX / layerwise_sXX: magnitude pruning at sparsity XX %, mask fixed, 3 epochs fine-tune.
- structured_rXX:      XX % of the filters of every conv layer removed (L2 norm), 3 epochs fine-tune.
"""
import argparse
import os
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from common import (CKPT_DIR, RESULTS_DIR, ce_loss, evaluate, load_data, logits, set_seeds,
                    train_epoch, write_json)
from models import STUDENT, TEACHER, build, n_nonzero, n_params
from pruning import (apply_masks, layer_sparsity, magnitude_masks, structured_prune,
                     weight_sparsity)

TRAIN_EPOCHS, TRAIN_LR = 10, 1e-3
FINETUNE_EPOCHS, FINETUNE_LR = 3, 3e-4
SPARSITIES = (0.25, 0.5, 0.75, 0.9, 0.95)
FILTER_RATIOS = (0.10, 0.25, 0.50)
STUDENT_SEEDS = (1, 2, 3)
T, ALPHA = 4.0, 0.5

JOB_DIR = RESULTS_DIR / "jobs"
# Resumable training state (model + optimizer + RNG). Large; kept outside the repo if
# LAB07_STATE_DIR is set, otherwise in checkpoints/state (git-ignored).
STATE_DIR = Path(os.environ.get("LAB07_STATE_DIR", CKPT_DIR / "state"))


def job_list():
    jobs = [{"id": "baseline", "kind": "train", "arch": "teacher", "loss": "ce",
             "epochs": TRAIN_EPOCHS, "lr": TRAIN_LR, "seed": 42}]
    for s in STUDENT_SEEDS:
        for loss in ("plain", "kd"):
            jobs.append({"id": f"student_{loss}_seed{s}", "kind": "train", "arch": "student",
                         "loss": "ce" if loss == "plain" else "kd",
                         "epochs": TRAIN_EPOCHS, "lr": TRAIN_LR, "seed": s})
    ft = {"epochs": FINETUNE_EPOCHS, "lr": FINETUNE_LR, "seed": 42}
    jobs.append({"id": "unstructured_s00", "kind": "unstructured", "scope": "global",
                 "sparsity": 0.0, **ft})
    for scope in ("global", "layerwise"):
        for s in SPARSITIES:
            jobs.append({"id": f"{scope}_s{round(s * 100):02d}", "kind": "unstructured",
                         "scope": scope, "sparsity": s, **ft})
    for r in FILTER_RATIOS:
        jobs.append({"id": f"structured_r{round(r * 100):02d}", "kind": "structured",
                     "ratio": r, **ft})
    return jobs


def load_final(job_id: str):
    ckpt = torch.load(CKPT_DIR / f"{job_id}_final.pt")
    model = build(ckpt["arch"])
    model.load_state_dict(ckpt["state_dict"])
    return model


def teacher_logits():
    """Logits of the trained baseline on the 55k training images (computed once, cached)."""
    path = STATE_DIR / "teacher_train_logits.pt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(logits(load_final("baseline"), "train"), path)
    return torch.load(path)


def kd_loss_fn(t_logits):
    def loss(out, y, idx):
        ce = F.cross_entropy(out, y)
        # KL between the softened teacher and student distributions (Hinton et al. 2015).
        kl = F.kl_div(F.log_softmax(out / T, dim=1), F.log_softmax(t_logits[idx] / T, dim=1),
                      reduction="batchmean", log_target=True)
        return ALPHA * ce + (1 - ALPHA) * T * T * kl
    return loss


def start(job):
    """Initial model, masks and the accuracy before any training/fine-tuning."""
    set_seeds(job["seed"])
    info, masks = {}, None
    if job["kind"] == "train":
        model = build(TEACHER if job["arch"] == "teacher" else STUDENT)
    else:
        base = load_final("baseline")
        if job["kind"] == "unstructured":
            masks = magnitude_masks(base, job["sparsity"], job["scope"])
            apply_masks(base, masks)
            model = base
        else:
            model = structured_prune(base, job["ratio"])
        info["before_finetune_val_acc"] = evaluate(model, "val")[0]
        info["before_finetune_test_acc"] = evaluate(model, "test")[0]
    return model, masks, info


def run_job(job, deadline):
    """Returns True when the job is finished, False when the time budget ran out."""
    if (JOB_DIR / f"{job['id']}.json").exists():
        return True
    state_path = STATE_DIR / f"{job['id']}.pt"
    if state_path.exists():
        st = torch.load(state_path)
        model = build(st["arch"])
        model.load_state_dict(st["model"])
        masks, info, history = st["masks"], st["info"], st["history"]
        opt = torch.optim.Adam(model.parameters(), lr=job["lr"])
        opt.load_state_dict(st["optimizer"])
        gen = torch.Generator()
        gen.set_state(st["gen"])
    else:
        model, masks, info = start(job)
        opt = torch.optim.Adam(model.parameters(), lr=job["lr"])
        gen = torch.Generator().manual_seed(job["seed"])
        history = []

    loss_fn = kd_loss_fn(teacher_logits()) if job.get("loss") == "kd" else ce_loss
    after_step = (lambda: apply_masks(model, masks)) if masks is not None else None

    while len(history) < job["epochs"]:
        est = statistics.median(h["epoch_s"] for h in history) if history else 45.0
        if deadline is not None and time.time() + 1.15 * est > deadline:
            return False
        t0 = time.time()
        tr_loss, tr_acc = train_epoch(model, opt, gen, loss_fn, after_step)
        epoch_s = time.time() - t0
        va_acc, va_loss = evaluate(model, "val")
        history.append({"epoch": len(history) + 1, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": va_loss, "val_acc": va_acc, "epoch_s": round(epoch_s, 2)})
        print(f"  {job['id']} epoch {len(history)}/{job['epochs']}: val_acc {va_acc:.4f} "
              f"({epoch_s:.1f} s)", flush=True)
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        torch.save({"arch": model.arch, "model": model.state_dict(), "masks": masks,
                    "optimizer": opt.state_dict(), "gen": gen.get_state(), "info": info,
                    "history": history}, state_path)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": model.arch, "state_dict": model.state_dict()},
               CKPT_DIR / f"{job['id']}_final.pt")
    test_acc, test_loss = evaluate(model, "test")
    write_json(JOB_DIR / f"{job['id']}.json", {
        **job, **info, "arch_dims": model.arch, "params": n_params(model),
        "nonzero_params": n_nonzero(model), "weight_sparsity": round(weight_sparsity(model), 4),
        "layer_sparsity": layer_sparsity(model), "test_acc": test_acc, "test_loss": test_loss,
        "final_val_acc": history[-1]["val_acc"],
        "train_time_s": round(sum(h["epoch_s"] for h in history), 1), "history": history})
    print(f"done {job['id']}: test_acc {test_acc:.4f}", flush=True)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget", type=float, default=None, help="seconds")
    parser.add_argument("--only", default=None, help="run only jobs whose id starts with this")
    args = parser.parse_args()
    deadline = time.time() + args.budget if args.budget else None
    load_data()
    jobs = [j for j in job_list() if args.only is None or j["id"].startswith(args.only)]
    for job in jobs:
        if not run_job(job, deadline):
            break
    pending = [j["id"] for j in jobs if not (JOB_DIR / f"{j['id']}.json").exists()]
    print(f"PENDING {len(pending)}" + (f": {', '.join(pending)}" if pending else ""))


if __name__ == "__main__":
    main()
