"""Data pipeline for the NPC dialogue project (same structure as Lab 4).

    python project/src/pipeline.py

Ingest -> validate -> clean -> split -> vocabulary (train only) -> audit sample -> hashes.

Ingest    data/raw/teacher_requests.jsonl (one record per teacher request) -> one row per line.
Validate  labels in the fixed sets, every combination present, parse failures counted. Reports
          only, changes nothing.
Clean     fixed rules, no statistics learned from the data, every removal counted with a reason:
          normalise quotes/spaces; remove too short / too long / not English / stage directions /
          lines that name the personality; remove exact and near-duplicates. Deduplication runs
          BEFORE the split, so the same line can never end up in train and test.
Split     10% of the 240 combinations are held out completely (unseen-combination test); the lines
          of the other combinations are split randomly 80/10/10 into train / val / test_seen.
Vocab     characters seen in train only (+ special and label tokens); anything else becomes <unk>.
"""
import csv
import random
import re
import sys
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CONFIG, PROJECT_DIR, path, read_jsonl, sha256_file, write_json, write_jsonl  # noqa: E402
from labels import ACTIONS, PERSONALITIES, RELATIONSHIPS, combinations  # noqa: E402

C = CONFIG["clean"]
SPLIT = CONFIG["split"]

# words that would simply name the personality instead of showing it
LABEL_WORDS = {
    "greedy": [r"greedy"], "cowardly": [r"cowardly", r"coward"], "loyal": [r"loyal"],
    "arrogant": [r"arrogant"], "kind": [r"i am kind", r"i'm kind"], "grumpy": [r"grumpy"],
    "sarcastic": [r"sarcastic", r"sarcasm"], "fanatical": [r"fanatical", r"fanatic"],
}
STAGE_DIRECTION = re.compile(r"\*[^*]+\*|\([^)]*\)|\[[^\]]*\]|^[A-Z][\w ]{0,20}:\s")
REPLACE = {"‘": "'", "’": "'", "“": '"', "”": '"', "—": " - ",
           "–": "-", "…": "...", " ": " "}


# ---- ingest / validate -------------------------------------------------------------------------
def ingest():
    records = read_jsonl(path("raw"))
    rows = []
    for rec in records:
        for i, text in enumerate(rec["lines"]):
            rows.append({"id": f"{rec['request_id']}|{i}", "request_id": rec["request_id"],
                         "personality": rec["personality"], "action": rec["action"],
                         "relationship": rec["relationship"], "raw_text": text})
    return records, rows


def validate(records, rows):
    problems = []
    for r in rows:
        if r["personality"] not in PERSONALITIES or r["action"] not in ACTIONS \
                or r["relationship"] not in RELATIONSHIPS:
            problems.append(f"unknown label in {r['id']}")
    per_combo = Counter((r["personality"], r["action"], r["relationship"]) for r in rows)
    missing = [c for c in combinations() if c not in per_combo]
    return {
        "requests": len(records),
        "requests_unparseable": sum(1 for r in records if not r["lines"]),
        "requests_wrong_line_count": sum(1 for r in records if r["lines"] and len(r["lines"]) != 10),
        "models": sorted({r["model"] for r in records}),
        "raw_lines": len(rows),
        "combinations_present": len(per_combo), "combinations_missing": len(missing),
        "label_problems": problems[:20], "n_label_problems": len(problems)}


# ---- clean -------------------------------------------------------------------------------------
def normalise(text):
    for a, b in REPLACE.items():
        text = text.replace(a, b)
    text = re.sub(r"\s+", " ", text).strip()
    while len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    return text


def removal_reason(text, personality):
    if len(text) < C["min_chars"]:
        return "too_short"
    if len(text.split()) > C["max_words"]:
        return "too_long"
    if sum(ch.isascii() for ch in text) / len(text) < C["min_ascii_share"]:
        return "not_english"
    if STAGE_DIRECTION.search(text):
        return "stage_direction_or_speaker_name"
    low = text.lower()
    if any(re.search(rf"\b{w}\b", low) for w in LABEL_WORDS[personality]):
        return "names_the_personality"
    return None


def key(text):
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def trigrams(text):
    k = key(text)
    return {k[i:i + 3] for i in range(len(k) - 2)}


def clean(rows):
    kept, removed = [], []
    seen_exact = set()
    near_pool = {p: [] for p in PERSONALITIES}     # near-duplicate check within the same personality
    for r in rows:
        text = normalise(r["raw_text"])
        reason = removal_reason(text, r["personality"])
        if reason is None:
            if key(text) in seen_exact:
                reason = "exact_duplicate"
            else:
                grams = trigrams(text)
                for other in near_pool[r["personality"]]:
                    union = len(grams | other)
                    if union and len(grams & other) / union >= C["near_duplicate_jaccard"]:
                        reason = "near_duplicate"
                        break
        if reason:
            removed.append({**r, "text": text, "reason": reason})
            continue
        seen_exact.add(key(text))
        near_pool[r["personality"]].append(trigrams(text))
        kept.append({k: v for k, v in r.items() if k != "raw_text"} | {"text": text})
    return kept, removed


# ---- split / vocab -----------------------------------------------------------------------------
def choose_unseen_combos(rng):
    combos = combinations()
    n = round(SPLIT["unseen_combo_share"] * len(combos))
    while True:
        unseen = set(rng.sample(combos, n))
        rest = [c for c in combos if c not in unseen]
        # every single label value must still occur in training
        if all({c[i] for c in rest} == set(lab) for i, lab in
               enumerate((PERSONALITIES, ACTIONS, RELATIONSHIPS))):
            return unseen


def split(kept, rng):
    unseen = choose_unseen_combos(rng)
    test_unseen = [r for r in kept if (r["personality"], r["action"], r["relationship"]) in unseen]
    rest = [r for r in kept if (r["personality"], r["action"], r["relationship"]) not in unseen]
    rng.shuffle(rest)
    n_val, n_test = round(SPLIT["val_share"] * len(rest)), round(SPLIT["test_share"] * len(rest))
    return {"train": rest[n_val + n_test:], "val": rest[:n_val], "test_seen": rest[n_val:n_val + n_test],
            "test_unseen": test_unseen}, sorted(unseen)


def build_vocab(train):
    chars = sorted({ch for r in train for ch in r["text"]})
    specials = ["<pad>", "<unk>", "<sep>", "<eos>"]
    labels = [f"<p:{p}>" for p in PERSONALITIES] + [f"<a:{a}>" for a in ACTIONS] + \
             [f"<r:{r}>" for r in RELATIONSHIPS]
    return {"specials": specials, "labels": labels, "chars": chars,
            "itos": specials + labels + chars}


# ---- main --------------------------------------------------------------------------------------
def main():
    seed = CONFIG["seed"]
    rng = random.Random(seed)
    interim, processed, results = path("interim"), path("processed"), path("results")

    records, rows = ingest()
    report = {"raw_sha256": sha256_file(path("raw")), "validation": validate(records, rows)}
    print("validation:", report["validation"])

    kept, removed = clean(rows)
    write_jsonl(interim / "removed_lines.jsonl", removed)
    report["cleaning"] = {"raw_lines": len(rows), "kept": len(kept),
                          "removed_by_reason": dict(Counter(r["reason"] for r in removed))}
    print("cleaning:", report["cleaning"])

    splits, unseen = split(kept, rng)
    for name, part in splits.items():
        write_jsonl(processed / f"{name}.jsonl", part)
    vocab = build_vocab(splits["train"])
    write_json(processed / "vocab.json", vocab)
    per_combo = Counter((r["personality"], r["action"], r["relationship"]) for r in kept)
    words = [len(r["text"].split()) for r in kept]
    report["split"] = {name: len(part) for name, part in splits.items()}
    report["unseen_combinations"] = ["-".join(c) for c in unseen]
    report["lines_per_combination"] = {"min": min(per_combo.values()), "max": max(per_combo.values()),
                                       "mean": round(len(kept) / len(per_combo), 2)}
    report["words_per_line"] = {"min": min(words), "max": max(words), "mean": round(sum(words) / len(words), 2)}
    report["vocab_size"] = len(vocab["itos"])
    report["characters_in_train"] = len(vocab["chars"])
    unk = sum(1 for name in ("val", "test_seen", "test_unseen") for r in splits[name]
              for ch in r["text"] if ch not in set(vocab["chars"]))
    report["unknown_chars_outside_train"] = unk
    print("split:", report["split"])

    # random sample for checking by hand (columns ok / note are filled in manually)
    sample = random.Random(seed).sample(kept, min(CONFIG["audit"]["sample_size"], len(kept)))
    results.mkdir(parents=True, exist_ok=True)
    with open(results / "audit_sample.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "personality", "action", "relationship", "text", "ok", "note"])
        w.writeheader()
        for r in sample:
            w.writerow({k: r[k] for k in ("id", "personality", "action", "relationship", "text")} | {"ok": "", "note": ""})

    report["hashes"] = {f"{name}.jsonl": sha256_file(processed / f"{name}.jsonl") for name in splits}
    report["hashes"]["vocab.json"] = sha256_file(processed / "vocab.json")
    write_json(results / "data_report.json", report)
    (results / "dataset_manifest.yaml").write_text(yaml.safe_dump(
        {"raw_file": str(path("raw").relative_to(PROJECT_DIR)), "raw_sha256": report["raw_sha256"],
         "processed_sha256": report["hashes"], "counts": report["split"], "config": CONFIG},
        sort_keys=False))
    print("written:", processed, results / "data_report.json")


if __name__ == "__main__":
    main()
