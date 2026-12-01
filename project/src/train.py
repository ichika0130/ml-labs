"""Train the baseline character-level GPT (settings in config.yaml, section model / train).

    python project/src/train.py                # train (resumes from checkpoints/ if present)
    python project/src/train.py --budget 150   # stop after ~150 s; run again to continue

AdamW, linear warm-up then cosine decay, gradient clipping, validation loss every eval_every
steps, early stopping on validation loss. The best weights (lowest validation loss) are saved to
models/baseline.pt; the run is logged to MLflow (project/mlruns) and results/train_history.csv.
"""
import argparse
import csv
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CONFIG, PROJECT_DIR, path, read_jsonl, set_seeds  # noqa: E402
from model import GPT, Vocab, n_params  # noqa: E402

M, T = CONFIG["model"], CONFIG["train"]


def load_split(name, vocab):
    return [vocab.encode(r) for r in read_jsonl(path("processed") / f"{name}.jsonl")]


def batch(seqs, vocab):
    """Pad to the longest sequence in the batch. Targets are the next token; label tokens and
    padding are ignored in the loss (-100)."""
    n = max(len(s) for s in seqs)
    x = torch.full((len(seqs), n - 1), vocab.pad)
    y = torch.full((len(seqs), n - 1), -100)
    for i, s in enumerate(seqs):
        s = torch.tensor(s)
        x[i, :len(s) - 1] = s[:-1]
        y[i, :len(s) - 1] = s[1:]
        y[i, :3] = -100                      # positions that would predict label tokens / <sep>
    return x, y


def loss_on(model, x, y):
    logits, _ = model(x)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100,
                           reduction="sum"), int((y != -100).sum())


@torch.no_grad()
def mean_loss(model, seqs, vocab, bs=128):
    model.eval()
    total, count = 0.0, 0
    for i in range(0, len(seqs), bs):
        loss, n = loss_on(model, *batch(seqs[i:i + bs], vocab))
        total, count = total + loss.item(), count + n
    return total / count


def lr_at(step):
    if step < T["warmup_steps"]:
        return T["lr"] * (step + 1) / T["warmup_steps"]
    p = (step - T["warmup_steps"]) / max(1, T["max_steps"] - T["warmup_steps"])
    return T["min_lr"] + 0.5 * (T["lr"] - T["min_lr"]) * (1 + math.cos(math.pi * min(1.0, p)))


def build(vocab):
    return GPT(len(vocab), M["block_size"], M["n_layer"], M["n_head"], M["d_model"], M["dropout"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=None)
    args = ap.parse_args()
    deadline = time.time() + args.budget if args.budget else None

    set_seeds()
    vocab = Vocab.load(path("processed") / "vocab.json")
    train, val = load_split("train", vocab), load_split("val", vocab)
    assert max(len(s) for s in train + val) <= M["block_size"] + 1, "increase block_size"
    model = build(vocab)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": T["weight_decay"]},
                             {"params": no_decay, "weight_decay": 0.0}], lr=T["lr"], betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(CONFIG["seed"])
    state = {"step": 0, "best_val": float("inf"), "bad_evals": 0, "history": [], "train_s": 0.0}
    ckpt = path("checkpoints") / "train_state.pt"
    if ckpt.exists():
        st = torch.load(ckpt)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        gen.set_state(st["gen"])
        state = st["state"]
        print(f"resumed at step {state['step']}")
    print(f"model: {n_params(model):,} parameters; {len(train)} train / {len(val)} val lines", flush=True)

    t_chunk = time.time()
    while state["step"] < T["max_steps"] and state["bad_evals"] < T["patience_evals"]:
        if deadline and time.time() > deadline:
            break
        model.train()
        idx = torch.randint(len(train), (T["batch_size"],), generator=gen)
        x, y = batch([train[i] for i in idx], vocab)
        for g in opt.param_groups:
            g["lr"] = lr_at(state["step"])
        loss, n = loss_on(model, x, y)
        opt.zero_grad(set_to_none=True)
        (loss / n).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), T["grad_clip"])
        opt.step()
        state["step"] += 1
        if state["step"] % T["eval_every"] == 0:
            state["train_s"] += time.time() - t_chunk
            t_chunk = time.time()
            tr, va = mean_loss(model, train[:500], vocab), mean_loss(model, val, vocab)
            improved = va < state["best_val"]
            state["history"].append({"step": state["step"], "train_loss": round(tr, 4), "val_loss": round(va, 4),
                                     "lr": lr_at(state["step"]), "train_s": round(state["train_s"], 1)})
            if improved:
                state["best_val"], state["bad_evals"] = va, 0
                path("model").parent.mkdir(parents=True, exist_ok=True)
                torch.save({"config": M, "itos": vocab.itos, "state_dict": model.state_dict(),
                            "step": state["step"], "val_loss": va}, path("model"))
            else:
                state["bad_evals"] += 1
            print(f"step {state['step']}: train {tr:.4f} val {va:.4f} (ppl {math.exp(va):.2f})"
                  f"{' *' if improved else ''}", flush=True)
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(),
                        "state": state}, ckpt)

    finished = state["step"] >= T["max_steps"] or state["bad_evals"] >= T["patience_evals"]
    with open(path("results") / "train_history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["step", "train_loss", "val_loss", "lr", "train_s"])
        w.writeheader()
        w.writerows(state["history"])
    if finished:
        try:
            import mlflow
            mlflow.set_tracking_uri((PROJECT_DIR / "mlruns").as_uri())
            mlflow.set_experiment("npc-dialogue")
            with mlflow.start_run(run_name="baseline-char-gpt"):
                mlflow.log_params({**{f"model.{k}": v for k, v in M.items()},
                                   **{f"train.{k}": v for k, v in T.items()}, "seed": CONFIG["seed"]})
                for h in state["history"]:
                    mlflow.log_metrics({"train_loss": h["train_loss"], "val_loss": h["val_loss"]}, step=h["step"])
                mlflow.log_metric("best_val_loss", state["best_val"])
        except ImportError:
            pass
        print(f"FINISHED at step {state['step']}, best val loss {state['best_val']:.4f}")
    else:
        print(f"PAUSED at step {state['step']} (run again to continue)")


if __name__ == "__main__":
    main()
