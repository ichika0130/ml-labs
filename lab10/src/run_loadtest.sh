#!/usr/bin/env bash
# One load-test level: start the service (1 worker, 1 torch thread, fresh log), wait for /health,
# run Locust headless for DURATION with USERS users, stop the service, keep Locust's CSV and the
# server-side request log for that level.
#   bash lab10/src/run_loadtest.sh <users> [duration]
set -euo pipefail
USERS=$1; DURATION=${2:-30s}
LAB=$(cd "$(dirname "$0")/.." && pwd)
OUT=$LAB/results/loadtest; mkdir -p "$OUT"
LOGDIR=$(mktemp -d)
PY=${PYTHON:-python}
LAB10_LOG_DIR=$LOGDIR LAB10_THREADS=1 $PY -m uvicorn service:app --app-dir "$LAB/src" --port 8000 \
  --workers 1 --log-level warning & SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for _ in $(seq 50); do curl -sf http://127.0.0.1:8000/health >/dev/null && break; sleep 0.2; done
LOCUST_TIMES_OUT=$OUT/u${USERS}_times.json $PY -m locust -f "$LAB/src/locustfile.py" --headless -H http://127.0.0.1:8000 -u "$USERS" -r "$USERS" \
  -t "$DURATION" --csv "$OUT/u$USERS" --only-summary --loglevel WARNING
cp "$LOGDIR/requests.jsonl" "$OUT/u${USERS}_server_requests.jsonl"
gzip -9 -f "$OUT/u${USERS}_times.json" "$OUT/u${USERS}_server_requests.jsonl"
rm -f "$OUT/u${USERS}_exceptions.csv" "$OUT/u${USERS}_failures.csv"
echo "load average: $(cut -d' ' -f1-3 /proc/loadavg 2>/dev/null || uptime)" > "$OUT/u${USERS}_env.txt"
