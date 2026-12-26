#!/usr/bin/env bash
# Usage: loadtest/run.sh <label> [target] [users]
# Starts the API, runs k6 in Docker against it, saves a JSON summary, stops the API.
set -u
label=$1; target=${2:-dataset}; vus=${3:-10}; port=8000
cd "$(dirname "$0")/.."
export PYTHONPATH=${SRC:-src}
.venv/Scripts/python -m uvicorn gridtoev.api:app --port $port --log-level error >/dev/null 2>&1 &
api=$!
for _ in $(seq 1 40); do curl -sf -m 2 "http://127.0.0.1:$port/health" >/dev/null && break; sleep 1; done
sleep 2
MSYS_NO_PATHCONV=1 docker run --rm -v "$(pwd -W)/loadtest:/t" grafana/k6 run --quiet \
  -e BASE_URL=http://host.docker.internal:$port -e TARGET="$target" -e VUS="$vus" \
  --summary-export "/t/results/$label.json" /t/predict.js | grep -E 'http_req_duration\.|http_reqs|http_req_failed\.|level=error' 
winpid=$(cat /proc/$api/winpid 2>/dev/null) && MSYS_NO_PATHCONV=1 taskkill /PID "$winpid" /T /F >/dev/null 2>&1
