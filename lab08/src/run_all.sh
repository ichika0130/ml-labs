#!/usr/bin/env bash
# Reproduce every Lab 8 result. Uses the repo's .venv unless PY is set; works from any directory.
# Needs the trained Lab 7 models in lab07/checkpoints (run lab07/src/run_all.sh first).
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-../.venv/bin/python}"
mkdir -p results
if [ ! -f ../lab07/checkpoints/baseline_final.pt ]; then
  echo "lab07/checkpoints is empty: run lab07/src/run_all.sh first" >&2; exit 1
fi
"$PY" src/print_versions.py | tee results/versions.txt
"$PY" src/manual_quant.py | tee results/manual_quant_stdout.txt      # task 1
"$PY" src/ptq.py variants                                           # tasks 2, 3, 5
"$PY" src/ptq.py calibration                                        # task 3
"$PY" src/onnx_export.py export                                     # task 4
for t in 1 4; do for b in 1 128; do
  "$PY" src/ptq.py latency --threads "$t" --batch "$b"
  "$PY" src/onnx_export.py latency --threads "$t" --batch "$b"
done; done
"$PY" src/ptq.py profile
"$PY" src/report_tables.py                                          # task 5
