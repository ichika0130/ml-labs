#!/usr/bin/env bash
# Reproduce every Lab 7 result. Uses the repo's .venv unless PY is set; works from any directory.
# jobs.py saves its state after every epoch: if it is interrupted, run this script again.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-../.venv/bin/python}"
mkdir -p results
"$PY" src/print_versions.py | tee results/versions.txt
"$PY" src/jobs.py                                   # tasks 1, 2, 4: all training runs
"$PY" src/measure.py sizes                          # task 3: size on disk, FLOPs
for t in 1 4; do for b in 1 128; do
  "$PY" src/measure.py latency --threads "$t" --batch "$b"   # task 3: latency
done; done
"$PY" src/measure.py sparse_bench                   # task 3: dense vs sparse kernels
"$PY" src/measure.py pool_check                     # task 3: why layer-wise looks faster
"$PY" src/summarize.py                              # tables and plots for tasks 2, 4, 5
