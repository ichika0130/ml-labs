#!/usr/bin/env bash
# Reproduce every Lab 9 result (protocol: lab09/protocol.md). Uses the repo's .venv unless PY is set.
# Needs the Lab 7 models (lab07/checkpoints) and the Lab 8 ONNX export (lab08/checkpoints/baseline.onnx,
# or LAB08_EXPORT_DIR). Plug the laptop in and close other applications first.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-../.venv/bin/python}"
mkdir -p results
"$PY" src/print_versions.py | tee results/versions.txt
"$PY" src/latency.py all        # tasks 2, 7: 5 sessions x 2 runtimes x {1, 4} threads + cold start
"$PY" src/scaling.py batch      # task 3
"$PY" src/scaling.py threads    # task 4
"$PY" src/roofline.py           # task 5
"$PY" src/energy.py             # task 6
"$PY" src/analyze.py            # tasks 2, 7: percentiles, histogram, cold start, comparison
