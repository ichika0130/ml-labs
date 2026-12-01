"""Shared paths, config and small helpers for the NPC dialogue project."""
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import yaml

PROJECT_DIR = Path(__file__).resolve().parent.parent
CONFIG = yaml.safe_load((PROJECT_DIR / "config.yaml").read_text())


def path(key: str) -> Path:
    return PROJECT_DIR / CONFIG["paths"][key]


def set_seeds(seed: int = CONFIG["seed"]) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def read_jsonl(p: Path):
    with open(p) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(p: Path, rows) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
