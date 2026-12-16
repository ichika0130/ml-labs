"""FastAPI inference service for the Lab 7 baseline CNN (Fashion-MNIST).

    uvicorn service:app --app-dir lab10/src --port 8000

Endpoints
  GET  /health   status, model version, number of requests served
  POST /predict  {"image": [[28 floats in [0, 1]] x 28]} -> probabilities, prediction, confidence
  GET  /drift    drift check on the most recent requests (?window=200)

Invalid input (wrong shape, out of range, NaN, missing field, wrong type) -> HTTP 400 with a message.
The model is loaded once at start-up. Settings via environment variables:
LAB10_MODEL_DIR (default lab10/model), LAB10_LOG_DIR (default lab10/logs), LAB10_THREADS (default 1).
"""
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from model_def import CLASSES, CNN
from monitoring import Monitor
from preprocess import InputError, input_hash, summary_feature, to_tensor, validate

LAB_DIR = Path(__file__).resolve().parent.parent
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("lab10.service")


class PredictRequest(BaseModel):
    image: list[list[float]]


class PredictResponse(BaseModel):
    prediction: int
    label: str
    confidence: float
    probabilities: list[float]
    model_version: str
    latency_ms: float


def load_model(model_dir: Path):
    app.state.loads += 1                                     # counted to show predict never reloads
    ck = torch.load(model_dir / "model.pt", map_location="cpu")
    model = CNN(**ck["arch"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    ref = np.load(model_dir / "reference.npz")["input_mean"]
    return model, ck, ref


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_dir = Path(os.environ.get("LAB10_MODEL_DIR", LAB_DIR / "model"))
    log_dir = Path(os.environ.get("LAB10_LOG_DIR", LAB_DIR / "logs"))
    torch.set_num_threads(int(os.environ.get("LAB10_THREADS", "1")))
    t0 = time.perf_counter()
    app.state.loads = 0
    model, ck, ref = load_model(model_dir)
    app.state.model, app.state.meta = model, ck
    app.state.monitor = Monitor(log_dir, ref)
    log.info("model %s loaded in %.1f ms (%d threads)", ck["version"], 1e3 * (time.perf_counter() - t0),
             torch.get_num_threads())
    yield


app = FastAPI(title="Lab 10 Fashion-MNIST classifier", lifespan=lifespan)


def bad_request(msg: str) -> JSONResponse:
    return JSONResponse(status_code=400, content={"error": "invalid input", "detail": msg})


@app.exception_handler(RequestValidationError)
async def on_validation_error(_request: Request, exc: RequestValidationError):
    errs = exc.errors()
    first = errs[0] if errs else {}
    where = ".".join(str(x) for x in first.get("loc", []) if x != "body")
    return bad_request(f"{where or 'body'}: {first.get('msg', 'invalid request')}; "
                       'expected {"image": 28 rows of 28 numbers in [0, 1]}')


@app.exception_handler(InputError)
async def on_input_error(_request: Request, exc: InputError):
    return bad_request(str(exc))


@app.get("/health")
def health():
    m = app.state.meta
    return {"status": "ok", "model_version": m["version"], "test_accuracy": m["test_accuracy"],
            "requests_served": app.state.monitor.count, "model_loads": app.state.loads}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    t0 = time.perf_counter()
    arr = validate(req.image)                                # raises InputError -> 400
    m = app.state.meta
    with torch.no_grad():
        probs = torch.softmax(app.state.model(to_tensor(arr, m["mean"], m["std"])), dim=1)[0]
    pred = int(probs.argmax())
    conf = float(probs[pred])
    latency = 1e3 * (time.perf_counter() - t0)
    app.state.monitor.log_request({
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "input_hash": input_hash(arr), "prediction": pred,
        "confidence": round(conf, 4), "latency_ms": round(latency, 3),
        "input_mean": round(summary_feature(arr), 5)})
    return PredictResponse(prediction=pred, label=CLASSES[pred], confidence=conf,
                           probabilities=[float(p) for p in probs], model_version=m["version"],
                           latency_ms=round(latency, 3))


@app.get("/drift")
def drift(window: int = 200):
    return app.state.monitor.check(window, source="endpoint")
