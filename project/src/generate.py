"""Generate the teacher dataset with a local Ollama model (runs on the Mac, standard library only).

    caffeinate -i python3 project/src/generate.py                 # 1 request per combination
    caffeinate -i python3 project/src/generate.py --rounds 3      # later: 3 per combination
    python3 project/src/generate.py --model qwen2.5:3b            # smaller teacher if 7B is too heavy

Every request asks for LINES_PER_REQUEST lines for one (personality, action, relationship)
combination. Each request is appended to data/raw/teacher_requests.jsonl together with the
model name and digest, sampling options, seed, the full prompt and the raw answer, so the
dataset can be audited and regenerated. Requests already in the file are skipped, so the
script can be stopped (Ctrl-C) and started again at any time.
"""
import argparse
import hashlib
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from labels import SYSTEM_PROMPT, combinations, user_prompt  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_FILE = PROJECT_DIR / "data" / "raw" / "teacher_requests.jsonl"
OLLAMA = "http://localhost:11434"
LINES_PER_REQUEST = 10
OPTIONS = {"temperature": 0.9, "top_p": 0.95, "num_predict": 1200}


def post(path, payload, timeout=600):
    req = urllib.request.Request(OLLAMA + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def model_digest(model):
    try:
        with urllib.request.urlopen(OLLAMA + "/api/tags", timeout=10) as r:
            for m in json.loads(r.read())["models"]:
                if m["name"] == model:
                    return m.get("digest", "")
    except OSError as e:
        sys.exit(f"Cannot reach Ollama at {OLLAMA} ({e}). Is the Ollama app running?")
    sys.exit(f"Model {model} not found. Run: ollama pull {model}")


def done_ids():
    if not RAW_FILE.exists():
        return set()
    ids = set()
    with open(RAW_FILE) as f:
        for line in f:
            if line.strip():
                ids.add(json.loads(line)["request_id"])
    return ids


def parse_lines(text):
    try:
        lines = json.loads(text).get("lines", [])
        return [s for s in lines if isinstance(s, str)]
    except (json.JSONDecodeError, AttributeError):
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--rounds", type=int, default=1, help="requests per combination")
    args = ap.parse_args()

    digest = model_digest(args.model)
    RAW_FILE.parent.mkdir(parents=True, exist_ok=True)
    finished = done_ids()
    todo = [(r, c) for r in range(args.rounds) for c in combinations()
            if f"{args.model}|r{r}|{'-'.join(c)}" not in finished]
    print(f"{len(todo)} requests to do ({len(finished)} already in {RAW_FILE.name})", flush=True)

    t_start = time.time()
    for i, (rnd, (pers, act, rel)) in enumerate(todo, 1):
        request_id = f"{args.model}|r{rnd}|{pers}-{act}-{rel}"
        seed = int(hashlib.sha256(request_id.encode()).hexdigest()[:8], 16)
        prompt = user_prompt(pers, act, rel, LINES_PER_REQUEST)
        t0 = time.time()
        resp = post("/api/chat", {
            "model": args.model, "stream": False, "format": "json",
            "options": {**OPTIONS, "seed": seed},
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": prompt}]})
        text = resp["message"]["content"]
        record = {
            "request_id": request_id, "round": rnd, "personality": pers, "action": act,
            "relationship": rel, "model": args.model, "model_digest": digest,
            "options": {**OPTIONS, "seed": seed}, "system_prompt": SYSTEM_PROMPT,
            "user_prompt": prompt, "response_text": text, "lines": parse_lines(text),
            "eval_tokens": resp.get("eval_count"), "seconds": round(time.time() - t0, 2),
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        with open(RAW_FILE, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        elapsed = time.time() - t_start
        eta = elapsed / i * (len(todo) - i) / 60
        print(f"[{i}/{len(todo)}] {pers:9s} {act:15s} {rel:8s} {len(record['lines']):2d} lines "
              f"({record['seconds']:.0f} s, about {eta:.0f} min left)", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
