"""Evaluate the baseline and write results/metrics.json (metrics defined in lab06/proposal.md).

    python project/src/evaluate.py

- Perplexity per character (incl. the end token) on val, test_seen and test_unseen; also with
  shuffled (wrong) labels on the same lines, which shows how much the model uses the labels.
- Condition classifier: TF-IDF character n-grams + logistic regression, one per label type,
  trained on the teacher's training lines. Its accuracy on the teacher's test lines is the upper
  bound; applied to generated lines it measures whether the model follows the requested labels.
- Generated lines (samples_per_combo per combination, all 240 combinations): condition accuracy
  for seen and unseen combinations, distinct-2, repetition rate, copy rate, unfinished rate.
- Model size on disk and latency per generated token (batch 1, key-value cache, CPU).
"""
import io
import math
import random
import re
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CONFIG, PROJECT_DIR, path, read_jsonl, set_seeds, write_json, write_jsonl  # noqa: E402
from labels import ACTIONS, PERSONALITIES, RELATIONSHIPS, combinations  # noqa: E402
from model import GPT, Vocab, n_params  # noqa: E402
from train import batch  # noqa: E402

E = CONFIG["eval"]
FIELDS = ("personality", "action", "relationship")
CHANCE = {"personality": 1 / len(PERSONALITIES), "action": 1 / len(ACTIONS),
          "relationship": 1 / len(RELATIONSHIPS)}


def load_model():
    ck = torch.load(path("model"))
    vocab = Vocab(ck["itos"])
    c = ck["config"]
    model = GPT(len(vocab), c["block_size"], c["n_layer"], c["n_head"], c["d_model"], c["dropout"])
    model.load_state_dict(ck["state_dict"])
    return model.eval(), vocab, ck


@torch.no_grad()
def perplexity(model, vocab, rows, bs=128):
    seqs = [vocab.encode(r) for r in rows]
    total, count = 0.0, 0
    for i in range(0, len(seqs), bs):
        x, y = batch(seqs[i:i + bs], vocab)
        logits, _ = model(x)
        total += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                                 ignore_index=-100, reduction="sum").item()
        count += int((y != -100).sum())
    return math.exp(total / count)


def shuffled_labels(rows, seed):
    """Same lines, each with a different random label combination."""
    rng = random.Random(seed)
    combos = combinations()
    out = []
    for r in rows:
        while True:
            c = rng.choice(combos)
            if c != (r["personality"], r["action"], r["relationship"]):
                break
        out.append({**r, "personality": c[0], "action": c[1], "relationship": c[2]})
    return out


def train_classifiers(train_rows):
    clfs = {}
    for f in FIELDS:
        clf = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
                            LogisticRegression(max_iter=3000, C=4.0))
        clf.fit([r["text"] for r in train_rows], [r[f] for r in train_rows])
        clfs[f] = clf
    return clfs


def condition_accuracy(clfs, rows):
    texts = [r["text"] for r in rows]
    preds = {f: clfs[f].predict(texts) for f in FIELDS}
    out = {f: round(sum(p == r[f] for p, r in zip(preds[f], rows)) / len(rows), 4) for f in FIELDS}
    out["all_three"] = round(sum(all(preds[f][i] == rows[i][f] for f in FIELDS)
                                 for i in range(len(rows))) / len(rows), 4)
    out["n_lines"] = len(rows)
    return out


def words(t):
    return re.findall(r"[a-z']+", t.lower())


def distinct2(texts):
    bigrams = [tuple(w[i:i + 2]) for t in texts for w in [words(t)] for i in range(len(w) - 1)]
    return round(len(set(bigrams)) / max(1, len(bigrams)), 4)


def repeats_trigram(t):
    w = words(t)
    tri = [tuple(w[i:i + 3]) for i in range(len(w) - 2)]
    return len(tri) != len(set(tri))


def key(t):
    return re.sub(r"[^a-z0-9 ]", "", t.lower()).strip()


def generate_all(model, vocab):
    gen = torch.Generator().manual_seed(CONFIG["seed"])
    rows = []
    for (p, a, r) in combinations():
        prefixes = torch.tensor([vocab.prefix(p, a, r)] * E["samples_per_combo"])
        outs = model.generate(prefixes, E["max_new_chars"], E["temperature"], vocab.eos, gen)
        for ids in outs:
            rows.append({"personality": p, "action": a, "relationship": r, "text": vocab.decode(ids),
                         "finished": vocab.eos in ids})
    return rows


@torch.no_grad()
def latency_per_token(model, vocab, threads):
    torch.set_num_threads(threads)
    prefix = torch.tensor([vocab.prefix("greedy", "gave_gift", "neutral")])
    n = min(E["latency_tokens"], model.block_size - prefix.shape[1])
    times = []
    for rep in range(6):                                   # first repetition = warm-up
        logits, past = model(prefix)
        pos = prefix.shape[1]
        nxt = logits[:, -1:].argmax(-1)
        for _ in range(n):
            t0 = time.perf_counter()
            logits, past = model(nxt, past, start=pos)
            dt = time.perf_counter() - t0
            if rep > 0:
                times.append(dt)
            pos += 1
            nxt = logits[:, -1:].argmax(-1)
    return round(statistics.median(times) * 1e3, 4)


def main():
    set_seeds()
    model, vocab, ck = load_model()
    proc = path("processed")
    split = {n: read_jsonl(proc / f"{n}.jsonl") for n in ("train", "val", "test_seen", "test_unseen")}
    unseen_combos = {(r["personality"], r["action"], r["relationship"]) for r in split["test_unseen"]}

    ppl = {n: round(perplexity(model, vocab, split[n]), 4) for n in ("val", "test_seen", "test_unseen")}
    ppl_wrong = {n: round(perplexity(model, vocab, shuffled_labels(split[n], CONFIG["seed"])), 4)
                 for n in ("test_seen", "test_unseen")}
    print("perplexity", ppl, "with wrong labels", ppl_wrong, flush=True)

    clfs = train_classifiers(split["train"])
    teacher_acc = {n: condition_accuracy(clfs, split[n]) for n in ("test_seen", "test_unseen")}
    print("classifier on teacher lines", teacher_acc, flush=True)

    generated = generate_all(model, vocab)
    write_jsonl(path("results") / "generated_samples.jsonl", generated)
    gen_seen = [g for g in generated if (g["personality"], g["action"], g["relationship"]) not in unseen_combos]
    gen_unseen = [g for g in generated if (g["personality"], g["action"], g["relationship"]) in unseen_combos]
    gen_texts = [g["text"] for g in generated]
    train_keys = {key(r["text"]) for r in split["train"]}
    teacher_sample = random.Random(CONFIG["seed"]).sample(
        split["train"] + split["val"] + split["test_seen"] + split["test_unseen"], len(generated))

    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    metrics = {
        "model": {"type": "character-level GPT, 3 label tokens + <sep> prefix", "parameters": n_params(model),
                  "config": ck["config"], "best_step": ck["step"], "best_val_loss": round(ck["val_loss"], 4),
                  "size_bytes_state_dict_fp32": buf.tell(),
                  "size_bytes_file": path("model").stat().st_size},
        "data": {n: len(split[n]) for n in split} | {"unseen_combinations": len(unseen_combos)},
        "perplexity_per_char": ppl,
        "perplexity_per_char_with_wrong_labels": ppl_wrong,
        "condition_classifier": {"chance": {f: round(v, 4) for f, v in CHANCE.items()},
                                 "on_teacher_lines (upper bound)": teacher_acc},
        "generated": {
            "n_lines": len(generated), "samples_per_combo": E["samples_per_combo"], "temperature": E["temperature"],
            "condition_accuracy_seen_combos": condition_accuracy(clfs, gen_seen),
            "condition_accuracy_unseen_combos": condition_accuracy(clfs, gen_unseen),
            "distinct_2": distinct2(gen_texts),
            "distinct_2_teacher_same_size": distinct2([r["text"] for r in teacher_sample]),
            "repetition_rate": round(sum(map(repeats_trigram, gen_texts)) / len(gen_texts), 4),
            "copy_rate": round(sum(key(t) in train_keys for t in gen_texts) / len(gen_texts), 4),
            "unfinished_rate": round(sum(not g["finished"] for g in generated) / len(generated), 4),
            "mean_chars": round(statistics.mean(len(t) for t in gen_texts), 1)},
        "latency_ms_per_token_batch1_kvcache": {f"{t}_threads": latency_per_token(model, vocab, t) for t in (1, 4)},
        "constraints_from_proposal": {"latency_ms_per_token_max": 50, "size_MB_max": 5},
    }
    metrics["meets_size_limit"] = metrics["model"]["size_bytes_file"] / 1e6 <= 5
    metrics["meets_latency_limit"] = max(metrics["latency_ms_per_token_batch1_kvcache"].values()) <= 50
    metrics["environment_note"] = "Measured in the Linux ARM VM on the MacBook (4 vCPUs), PyTorch CPU."
    write_json(path("results") / "metrics.json", metrics)
    write_json(PROJECT_DIR / "metrics.json", metrics)          # milestone copy at the project root
    print(metrics["generated"], metrics["latency_ms_per_token_batch1_kvcache"])


if __name__ == "__main__":
    main()
