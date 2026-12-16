# Lab 10: Deployment and MLOps

## 1. Goal

Turn the Lab 7 Fashion-MNIST CNN into a small production-style service and put the usual MLOps checks around it:
- serve it with FastAPI, load the model once and reject bad input with clear 400 errors;
- test it with unit, API and regression tests, and run the tests in GitHub Actions on every push;
- load-test it with Locust at 1, 10, 50 and 100 concurrent users and compare with the offline latency of Lab 9;
- log every request, detect input drift (KS test and PSI), raise alerts, define a retraining policy, and name two sources of hidden technical debt.

## 2. Method

**Model and schemas (task 1).** The deployed model is the Lab 7 baseline CNN (1,035,132 parameters), the model whose accuracy was measured in Lab 8 (0.9231 on the 10,000 test images) and whose offline latency was measured in Lab 9. `src/make_artifacts.py` writes the deployment artifacts to `model/`: the weights together with the architecture, the normalisation constants (mean 0.2860, std 0.3530), a version string and the test accuracy (`model.pt`, 4.1 MB); 1,000 fixed test images drawn with seed 42 (`regression_set.npz`); and the drift reference (`reference.npz`, described below). Rebuilding the artifact gives the same accuracy, 0.9231.
- **Input:** `{"image": [[...28 numbers...], ... 28 rows]}`, one grayscale image as float32 values in [0, 1] (pixel / 255).
- **Output:** the 10 class probabilities, the predicted class and its name, the confidence, the model version and the server-side latency.
- The service, not the client, applies the standardisation, using the constants stored in the artifact. Lab 8 showed the cost of data that skips this step: calibrating on unstandardised images cost 17 points of accuracy.

**Service (task 2, `src/service.py`).** FastAPI with `/predict` (POST), `/health` (GET) and `/drift` (GET). The model is loaded once, in the start-up (lifespan) handler; `/health` reports how many times it was loaded, and the tests check that this stays 1. Input is checked in `src/preprocess.py`: shape 28 × 28, numbers only, no NaN or infinity, values in [0, 1]. Any violation, as well as a missing field, wrong JSON type or invalid JSON, returns **HTTP 400** with a message that says what is wrong (FastAPI's default would be 422). PyTorch uses 1 thread, as in the Lab 9 single-thread measurements.

**Tests (task 3, `tests/`, 28 tests).**
- **Preprocessing unit tests** (`test_preprocessing.py`): valid input, wrong shapes, values out of range, NaN and infinity, ragged rows, standardisation identical to `ToTensor() + Normalize()`, a stable input hash.
- **API tests** (`test_api.py`, `TestClient`): `/health`, a valid prediction (probabilities sum to 1, prediction = argmax), the model loaded once, 400 for each kind of bad input, and every request logged.
- **Regression test** (`test_regression.py`): accuracy on the 1,000 fixed images, sent through the API so that preprocessing is included, must be at least the Lab 8 accuracy minus 0.02 = **0.9031**.
- **Monitoring tests** (`test_monitoring.py`): PSI and KS on known distributions, that an alert file is written, and the retraining rules.

**Load test (task 4).** `src/locustfile.py`: each Locust user sends `/predict` requests back to back, with no wait time, using 200 regression images, so the number of users equals the number of requests in flight. `src/run_loadtest.sh <users>` starts a fresh service (1 Uvicorn worker, 1 PyTorch thread) and runs Locust headless for 30 s. Levels: 1, 10, 50, 100 users. Locust reports percentiles below 100 ms rounded to whole milliseconds, which is too coarse for a model that takes about 1–2 ms. The locustfile therefore also records the exact response time of every request, and `src/loadtest_table.py` computes the percentiles from those. Server-side latency comes from the request log. Locust and the service ran on the same machine.

**CI (task 5).** `.github/workflows/lab10-ci.yml` runs on every push. It installs Python 3.10, CPU-only PyTorch 2.3.1 and `requirements-ci.txt`, then runs `pytest lab10/tests`. The model artifact and the regression images are committed, so CI needs no download.

**Monitoring (task 6, `src/monitoring.py`).**
- **Request log:** every accepted request is appended to `logs/requests.jsonl`. Each record has the time, a hash of the input (SHA-256 of the float32 bytes, not the image itself), the prediction, the confidence, the latency and the input's mean intensity.
- **Drift:** the monitored feature is the mean pixel intensity of each input. The reference is this feature on 5,000 training images (seed 42). The current distribution is the last 200 requests. The service compares the two every 100 requests and on `GET /drift`, with `scipy.stats.ks_2samp` and with the PSI (10 bins at the reference deciles).
- **Alert:** p < 0.01 or PSI > 0.2. An alert is a WARNING line in the service log and a record in `logs/alerts.jsonl`.
- **Drift simulations:** `src/simulate_drift.py` runs a demonstration against the running service. `src/drift_sweep.py` measures, for several kinds of input shift, both what the monitor sees and the model's real accuracy.

**Environment.** As in Labs 5–9: the Linux ARM VM on the MacBook Air M5 (4 vCPUs, 3.9 GB RAM), Python 3.10.12, PyTorch 2.3.1, FastAPI 0.111.0, Uvicorn 0.30.1, Locust 2.28.0, SciPy 1.15.3.

| Task | Script | Results |
|---|---|---|
| 1 | `src/make_artifacts.py` | `model/` |
| 2 | `src/service.py`, `src/preprocess.py` | — |
| 3 | `tests/` | pytest output, CI |
| 4 | `src/run_loadtest.sh`, `src/locustfile.py`, `src/loadtest_table.py`, `src/latency_breakdown.py` | `loadtest.csv`, `loadtest.md`, `loadtest/`, `latency_breakdown.csv` |
| 5 | `../.github/workflows/lab10-ci.yml` | GitHub Actions runs |
| 6 | `src/monitoring.py`, `src/simulate_drift.py`, `src/drift_sweep.py`, `src/retrain_policy.py` | `drift_demo/`, `drift_sweep.csv` |
| 7 | `../project/src/serve.py`, `../project/tests/test_serve.py`, `../project/src/serve_demo.py` | `../project/results/serve_demo.json` |

## 3. Results

### 3.1 Tests and CI

All **28 tests pass** locally (4.3 s). The regression accuracy on the 1,000 fixed images is **0.9260**, above the threshold of 0.9031; on the full test set the model has 0.9231.

**Deliberately failing run.** In a copy of the folder, the standardisation in `preprocess.py` was removed. This is a realistic deployment bug: the service then feeds the model unstandardised images, a training–serving skew. Two tests fail: the preprocessing unit test and the regression test, whose accuracy drops to **0.7310**. The other 26 still pass, so a service with this bug would look healthy from `/health` and from the API tests alone.

CI runs (GitHub Actions, `lab10-ci`):
- **Passing:** [run #1](https://github.com/ichika0130/ml-labs/actions/runs/49843746466) (commit `9e476d4`, Lab 10) and [run #2](https://github.com/ichika0130/ml-labs/actions/runs/49847667249) (commit `2845ee4`) on `main`.
- **Deliberately failing:** [run #3](https://github.com/ichika0130/ml-labs/actions/runs/49850211211) on branch `ci-fail-demo` (commit `4708d29`, standardisation removed), status *Failure*: pytest exits with code 1. `main` is unaffected.

### 3.2 Load test (`results/loadtest.csv`)

| Users | Requests (30 s) | Failures | Throughput (req/s) | Client p50 (ms) | Client p95 (ms) | Client p99 (ms) | Server p50 (ms) | Server p95 (ms) | Server p99 (ms) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 8,760 | 0 | 294.9 | 3.13 | 4.47 | 6.38 | 1.74 | 2.29 | 2.99 |
| 10 | 13,643 | 0 | 456.0 | 20.84 | 32.30 | 43.56 | 11.36 | 18.36 | 22.92 |
| 50 | 13,668 | 0 | 457.2 | 107.25 | 136.22 | 185.22 | 13.94 | 23.04 | 29.18 |
| 100 | 13,572 | 0 | 454.7 | 216.90 | 263.20 | 299.08 | 13.59 | 23.07 | 29.21 |

Client = the time Locust waited for the response (HTTP, JSON, queueing, validation and model). Server = validation, preprocessing and model, measured inside `/predict`.

**Comparison with Lab 9.** Lab 9 measured the same model offline, PyTorch with 1 thread, at **p50 0.817 ms, p95 0.864 ms, p99 0.928 ms**. On the day of this lab the same forward pass took **1.58–1.61 ms** in the same VM (`results/latency_breakdown.csv` and a separate check with `inference_mode`, as in Lab 9). The machine was therefore about 2× slower than during Lab 9: same model, same code path, so the likely cause is the Mac's power or thermal state, not verified. Online latency is compared with the same-day offline number below.

| Step of one request (1 thread, in-process, same day) | p50 (ms) |
|---|---|
| JSON parsing (784 numbers) | 0.102 |
| Validation (list → array, checks) | 0.031 |
| Standardisation | 0.015 |
| Model forward pass | 1.580 |
| Softmax and output | 0.018 |
| Input hash | 0.008 |
| **Total** | **1.754** |

- **At 1 user the service adds little to the model.** The server-side p50 (1.74 ms) equals the sum of the steps (1.75 ms); the model is 90% of it. The client sees 3.13 ms: about 1.4 ms more for HTTP, FastAPI's request handling and Locust itself. Online p50 is 3.8× Lab 9's offline p50, but only 1.8× the same-day offline time.
- **Throughput saturates at about 456 requests/s from 10 users on.** At saturation the service completes one request every 2.2 ms, with Locust, Uvicorn and the model sharing 4 vCPUs. More users do not add throughput; they only wait in the queue.
- **Beyond saturation, latency grows linearly with users (Little's law).** With 50 users, 50 / 457.2 req/s = 109 ms, and the measured client p50 is 107 ms; with 100 users, 100 / 454.7 = 220 ms against a measured 217 ms. The extra latency is queueing, not slower inference.
- **Server-side latency rises from 1.7 to about 14 ms under load.** FastAPI runs the synchronous `/predict` in a thread pool, so several requests compute at the same time on 4 vCPUs that Locust also uses. The tail grows too: p99 29 ms against 3 ms at 1 user. A likely cause, not verified separately, is CPU contention between the request threads and Locust.
- **No request failed** at any level.
- The offline numbers of Lab 9 overestimate what a user gets by a factor of 4 at 1 user and of more than 100 at 50 users. For capacity planning, the useful numbers here are the saturation throughput and Little's law, not the model's latency.

### 3.3 Drift detection

**Demonstration against the service (`results/drift_demo/`).** 300 normal requests, then 300 with the same kind of images brightened by +0.10, which simulates for example a new camera or lighting. `service.log`:

```
16:10:58 INFO    model lab7-baseline-e12438e89ef9 loaded in 11.4 ms (1 threads)
16:10:59 INFO    drift check ok (auto, 200 requests): KS p=0.384, PSI=0.029
16:11:00 INFO    drift check ok (auto, 300 requests): KS p=0.94, PSI=0.061
16:11:00 INFO    drift check ok (endpoint, 300 requests): KS p=0.94, PSI=0.061
16:11:00 WARNING DRIFT ALERT: KS p=4.51e-05, PSI=0.279 (mean intensity 0.336 vs 0.284 in training)
16:11:00 WARNING DRIFT ALERT: KS p=4.64e-18, PSI=1.175 (mean intensity 0.387 vs 0.284 in training)
16:11:01 WARNING DRIFT ALERT: KS p=2.77e-21, PSI=1.257 (mean intensity 0.394 vs 0.284 in training)
16:11:01 WARNING DRIFT ALERT: KS p=2.77e-21, PSI=1.257 (mean intensity 0.394 vs 0.284 in training)
```

The checks over normal traffic pass. The first check after the shift, when 100 of the 200 requests in the window were shifted, already fires, on both criteria. `requests.jsonl` holds all 600 requests, and `alerts.jsonl` the 4 alerts: three automatic, one from `GET /drift`.

**What the monitor sees vs what happens to accuracy (`results/drift_sweep.csv`).** Window of 200 shifted requests; accuracy on all 1,000 shifted regression images.

| Input shift | Accuracy | Mean intensity | KS p | PSI | Alert |
|---|---|---|---|---|---|
| none | 0.926 | 0.296 | 0.37 | 0.074 | no |
| brightness +0.02 | 0.926 | 0.316 | 0.0063 | 0.127 | **yes** |
| brightness +0.05 | 0.929 | 0.345 | 6.5e-08 | 0.320 | **yes** |
| brightness +0.10 | 0.917 | 0.393 | 3.5e-22 | 1.275 | **yes** |
| brightness +0.20 | 0.864 | 0.483 | 2.8e-59 | 3.804 | **yes** |
| contrast ×0.8 | 0.918 | 0.237 | 1.8e-05 | 0.301 | **yes** |
| contrast ×0.6 | 0.879 | 0.178 | 1.3e-23 | 1.662 | **yes** |
| rotated 90° | **0.065** | 0.296 | 0.37 | 0.074 | **no** |
| upside down | **0.249** | 0.296 | 0.37 | 0.074 | **no** |

- **Drift is not the same as harm.** Brightness +0.02 and +0.05 trigger alerts, but accuracy does not change (0.926 and 0.929). With a window of 200, the KS test is sensitive enough to flag shifts that do not matter.
- **The monitor is blind to drift that keeps the mean intensity.** A 90° rotation or an upside-down image leaves the mean intensity exactly the same, so no alert is raised, while accuracy collapses to 0.065 and 0.249.
- **It measures one feature, not the model's performance.** Drift in a one-number summary of the input is a cheap early warning. It needs accuracy on labelled samples next to it, which leads to the retraining policy below.

### 3.4 Retraining policy (`src/retrain_policy.py`, tested)

A daily job runs the drift check on that day's requests and measures accuracy on a labelled sample of them; the labels come from human review of, for example, 200 requests a day. Retraining is triggered when:
1. the drift check has raised an alert on **3 consecutive days**; or
2. accuracy on the labelled sample is **more than 5 points below** the deployed model's reference accuracy (0.9231, so below 0.8731).

The 3-day rule absorbs short, harmless shifts. Section 3.3 shows that these happen: brightness +0.02 fires an alert with no loss of accuracy. The accuracy rule catches harmful drift that the input monitor cannot see, such as rotation. "5%" is read as 5 points absolute. A triggered retraining produces a candidate model that must pass the same CI tests and beat the deployed model on the regression set before it replaces it.

### 3.5 Hidden technical debt

1. **Monitoring debt: the drift monitor watches a proxy.** The only monitored signal is one summary feature of the input, the mean intensity. Section 3.3 shows that it raises false alarms (brightness +0.02, no accuracy change) and misses real failures (rotation: accuracy 0.065, no alert). The service would look healthy while being almost always wrong. As the system grows, people come to trust the green dashboard, and the gap between "no alert" and "working" becomes invisible. Paying the debt back:
   - monitor the model's outputs as well: the confidence distribution, the class frequencies, and the share of predictions with low confidence;
   - monitor several input features or a learned embedding;
   - most importantly, keep the labelled daily sample, which measures what actually matters.
2. **Training–serving skew through duplicated code and constants.** The model class and the normalisation constants exist twice:
   - for training, in `lab07/src/models.py` and `lab07/src/common.py`;
   - for serving, copied into `lab10/src/model_def.py`, with the constants copied into `make_artifacts.py`.

   The artifact now stores the constants, so the service reads them from there. But the training code still has its own copy, and nothing checks that the two stay equal. Section 3.1 shows what a mismatch costs: accuracy 0.926 → 0.731, silent at the API level and caught only by the regression test. The fix is one shared preprocessing package used by both training and serving, and an artifact that carries its preprocessing, as an ONNX graph with the normalisation inside would.

### 3.6 Individual project milestone: deployed prototype

The NPC dialogue model (Lab 8 §3.6 baseline, a character-level GPT with 1.83 M parameters) is now served by `project/src/serve.py`:
- **Endpoints:** `/generate` (POST: personality, action, relationship, number of lines 1–5, temperature, optional seed), `/labels` and `/health`.
- **Behaviour:** the model is loaded once. Unknown labels or out-of-range settings return 400 with the list of allowed values. Every request is logged.
- **Tests:** `project/tests/test_serve.py` has 10 tests, all passing: health and labels, output reproducible with a seed, 7 invalid requests, logging.
- **Measured** (`project/src/serve_demo.py` against the running service, `project/results/serve_demo.json`): one line per request has a client p50 of **105 ms** (max 200 ms) over 30 requests, and **2.11 ms per generated character** on the server. The offline number in `project/metrics.json` was 1.30 ms. The difference matches the about 2× slower machine on this day (§3.2), and both are far below the 50 ms per token limit of the proposal.
- **Quality:** the lines are still not fluent, which is expected of this small baseline. Example: greedy, gave_gift, neutral → *"Ah, a most is must hard those still fercy the worth."* The prototype is the deployment skeleton that the next model versions will plug into.
- **Limitation:** generation is serialised with a lock, one request at a time.

## 4. Conclusions

1. **Serving costs more than inference, and saturation determines latency.** At 1 user a request took 3.1 ms at the client: 1.75 ms of work in the service, of which 1.58 ms is the model, plus about 1.4 ms of HTTP and framework. From 10 users on, the single worker was saturated at about 456 requests/s. Latency then grew exactly as Little's law predicts, to 217 ms at 100 users, while no request failed. The offline benchmark of Lab 9 (0.82 ms) describes the model, not the service. It also had to be re-measured on the day, because the same machine was about 2× slower than during Lab 9.
2. **Tests are what catch silent failures.** A service with its standardisation removed still passed 26 of 28 tests, including all API tests, but the regression test caught it: 0.731 against the 0.9031 threshold. The regression test on fixed data through the real API is the test that protects against training–serving skew.
3. **Input-drift monitoring is necessary but not sufficient.** The KS and PSI monitor reacted within 100 requests to a brightness shift, but it also flagged shifts that did not hurt accuracy and missed rotations that destroyed it. The retraining policy therefore combines a persistence rule for drift alerts (3 days) with accuracy measured on labelled samples (5 points).

## How to reproduce

```bash
pip install -r lab10/requirements-ci.txt locust==2.28.0
python lab10/src/make_artifacts.py                 # only if model/ is missing (needs lab07 checkpoint)
python -m pytest lab10/tests -v
uvicorn service:app --app-dir lab10/src --port 8000
for u in 1 10 50 100; do bash lab10/src/run_loadtest.sh $u 30s; done && python lab10/src/loadtest_table.py
python lab10/src/latency_breakdown.py
python lab10/src/simulate_drift.py --url http://127.0.0.1:8000   # with the service running
python lab10/src/drift_sweep.py
```
