"""Deployed prototype of the NPC dialogue model (Lab 10 milestone): a FastAPI service.

    uvicorn serve:app --app-dir project/src --port 8010

GET  /health    status, model step, number of requests
GET  /labels    the allowed personalities, actions and relationships
POST /generate  {"personality": "greedy", "action": "gave_gift", "relationship": "neutral",
                 "n": 2, "temperature": 0.8, "seed": 1}  -> generated NPC lines

The model (models/baseline.pt) is loaded once at start-up. Unknown labels or out-of-range
settings give HTTP 400. Every request is logged to project/logs/requests.jsonl.
"""
import json
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CONFIG, PROJECT_DIR, path  # noqa: E402
from labels import ACTIONS, PERSONALITIES, RELATIONSHIPS  # noqa: E402
from model import GPT, Vocab  # noqa: E402

MAX_CHARS = CONFIG["eval"]["max_new_chars"]
LOCK = threading.Lock()


class GenerateRequest(BaseModel):
    personality: str
    action: str
    relationship: str
    n: int = Field(1, ge=1, le=5)
    temperature: float = Field(CONFIG["eval"]["temperature"], gt=0.0, le=1.5)
    seed: int | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    torch.set_num_threads(int(os.environ.get("NPC_THREADS", "1")))
    ck = torch.load(path("model"), map_location="cpu")
    vocab = Vocab(ck["itos"])
    c = ck["config"]
    model = GPT(len(vocab), c["block_size"], c["n_layer"], c["n_head"], c["d_model"], c["dropout"])
    model.load_state_dict(ck["state_dict"])
    app.state.model, app.state.vocab, app.state.step = model.eval(), vocab, ck["step"]
    app.state.log = Path(os.environ.get("NPC_LOG_DIR", PROJECT_DIR / "logs")) / "requests.jsonl"
    app.state.log.parent.mkdir(parents=True, exist_ok=True)
    app.state.count = 0
    yield


app = FastAPI(title="NPC dialogue prototype", lifespan=lifespan)


def bad(msg):
    return JSONResponse(status_code=400, content={"error": "invalid input", "detail": msg})


@app.exception_handler(RequestValidationError)
async def _invalid(_r: Request, exc: RequestValidationError):
    e = exc.errors()[0]
    return bad(f"{'.'.join(str(x) for x in e['loc'] if x != 'body')}: {e['msg']}")


@app.get("/health")
def health():
    return {"status": "ok", "model_step": app.state.step, "requests_served": app.state.count}


@app.get("/labels")
def labels():
    return {"personality": list(PERSONALITIES), "action": list(ACTIONS), "relationship": list(RELATIONSHIPS)}


@app.post("/generate")
def generate(req: GenerateRequest):
    for field, allowed in (("personality", PERSONALITIES), ("action", ACTIONS), ("relationship", RELATIONSHIPS)):
        if getattr(req, field) not in allowed:
            return bad(f"unknown {field} '{getattr(req, field)}'; allowed: {', '.join(allowed)}")
    t0 = time.perf_counter()
    v = app.state.vocab
    prefixes = torch.tensor([v.prefix(req.personality, req.action, req.relationship)] * req.n)
    gen = torch.Generator().manual_seed(req.seed) if req.seed is not None else None
    with LOCK:                                  # one generation at a time on the shared model
        outs = app.state.model.generate(prefixes, MAX_CHARS, req.temperature, v.eos, gen)
    lines = [v.decode(ids) for ids in outs]
    ms = 1e3 * (time.perf_counter() - t0)
    chars = sum(len(ids) for ids in outs)
    with LOCK, open(app.state.log, "a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **req.model_dump(),
                            "lines": lines, "latency_ms": round(ms, 1), "tokens": chars}) + "\n")
        app.state.count += 1
    return {"lines": lines, "latency_ms": round(ms, 1), "ms_per_token": round(ms / max(chars, 1), 3)}
