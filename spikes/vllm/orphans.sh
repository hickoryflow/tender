#!/bin/bash
# Phase 0 spike: when the vLLM API server dies hard, do its engine processes survive?
# Usage: orphans.sh <runtime-dir> <model-dir> <port>
set -u
RT=$1 MODEL=$2 PORT=$3
HF_HUB_OFFLINE=1 HF_HOME="$RT/hf-empty" VLLM_CACHE_ROOT="$RT/cache" VLLM_NO_USAGE_STATS=1 \
VLLM_CPU_KVCACHE_SPACE=1 \
  setsid "$RT/venv/bin/vllm" serve "$MODEL" --served-model-name m --host 127.0.0.1 --port "$PORT" \
  --max-model-len 2048 --disable-log-requests --disable-uvicorn-access-log >/tmp/orphans.log 2>&1 &
PID=$!
until curl -s -o /dev/null "127.0.0.1:$PORT/health"; do sleep 1; done
echo "ready; process group $PID:"; ps -o pid,ppid,rss,comm -g "$PID"
kill -KILL "$PID"; sleep 3
echo "after SIGKILL of the API server only:"; ps -o pid,ppid,rss,comm -g "$PID"
echo "health: $(curl -s -o /dev/null -w '%{http_code}' "127.0.0.1:$PORT/health")"
kill -KILL -- "-$PID"; sleep 2
echo "after SIGKILL of the process group:"; ps -o pid,ppid,rss,comm -g "$PID" || echo "(none left)"
