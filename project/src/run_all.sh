#!/usr/bin/env bash
# NPC dialogue project: rebuild everything from the raw teacher data.
# Step 0 (only to regenerate the data, needs Ollama on the Mac, about 40 min):
#   caffeinate -i python3 project/src/generate.py
# Uses the repo's .venv unless PY is set; works from any directory.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-../.venv/bin/python}"
"$PY" src/pipeline.py      # ingest, validate, clean, split, vocabulary, audit sample, hashes
"$PY" src/train.py         # baseline model -> models/baseline.pt (resumes if interrupted)
"$PY" src/evaluate.py      # -> results/metrics.json and metrics.json
