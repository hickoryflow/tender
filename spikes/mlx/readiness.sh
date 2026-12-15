#!/bin/sh
# Phase 0 spike: does mlx_lm.server answer /health before the weights are loaded?
# Usage: readiness.sh <runtime-dir> <model-dir> <port>
set -u
RT=$1 MODEL=$2 PORT=$3
HF_HUB_OFFLINE=1 HF_HOME="$RT/hf-empty" "$RT/venv/bin/python" -I -m mlx_lm server \
  --model "$MODEL" --host 127.0.0.1 --port "$PORT" --log-level CRITICAL >/tmp/readiness.log 2>&1 &
PID=$!
START=$(python3 -c 'import time; print(time.time())')
now() { python3 -c "import time; print(f'{time.time()-$START:6.2f}s')"; }
until curl -s -o /dev/null "127.0.0.1:$PORT/health"; do sleep 0.1; done
echo "$(now) /health $(curl -s "127.0.0.1:$PORT/health"), rss $(( $(ps -o rss= -p $PID) / 1024 ))MB"
curl -s "127.0.0.1:$PORT/v1/chat/completions" -d '{"model":"default_model","max_tokens":1,"messages":[{"role":"user","content":"hi"}]}' >/dev/null
echo "$(now) first 1-token completion returned, rss $(( $(ps -o rss= -p $PID) / 1024 ))MB"
curl -s "127.0.0.1:$PORT/v1/chat/completions" -d '{"model":"default_model","max_tokens":1,"messages":[{"role":"user","content":"hi"}]}' >/dev/null
echo "$(now) second 1-token completion returned"
kill -TERM $PID; wait $PID
echo "$(now) exited after SIGTERM; port open: $(curl -s -o /dev/null -w '%{http_code}' "127.0.0.1:$PORT/health")"
