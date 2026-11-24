#!/usr/bin/env bash
# Switch the GPU back to Qwen: stop Chandra's vLLM (:30114) and restart the Qwen llama-server
# (:9931) detached, exactly as it normally runs (from ~/dev, log ~/dev/llama-server-9931.log).
#   scripts/chandra-down.sh             # stop Chandra + start Qwen + health check
#   scripts/chandra-down.sh --no-qwen   # only stop Chandra
set -euo pipefail

PORT=${CHANDRA_PORT:-30114}
PIDF=$HOME/.cache/paperparse/chandra/vllm.pid
DEV=/home/dimi/dev

pids=$(pgrep -f "vllm serve .*--port $PORT" || true)
[ -f "$PIDF" ] && pids="$pids $(cat "$PIDF")"
if [ -n "${pids// /}" ]; then
  echo "chandra-down: stopping vLLM ($pids)"
  # shellcheck disable=SC2086
  kill $pids 2>/dev/null || true
  for _ in $(seq 60); do pgrep -f "vllm serve .*--port $PORT" >/dev/null || break; sleep 1; done
  pgrep -f "vllm serve .*--port $PORT" >/dev/null && { pkill -9 -f "vllm serve .*--port $PORT" || true; sleep 2; }
  # the engine core is a child process: wait until the GPU is free
  for _ in $(seq 60); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "${used:-99999}" -lt 2000 ] && break; sleep 1
  done
fi
rm -f "$PIDF"

[ "${1:-}" = "--no-qwen" ] && { echo "chandra-down: Chandra stopped; Qwen not started"; exit 0; }

if pgrep -f 'llama-server .*--port 9931' >/dev/null; then
  echo "chandra-down: Qwen already running"
else
  echo "chandra-down: starting Qwen llama-server on :9931 -> $DEV/llama-server-9931.log"
  cd "$DEV"
  setsid nohup ./llama.cpp-upstream/build/bin/llama-server \
    --model unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf \
    --mmproj unsloth/Qwen3.8-27B-GGUF/mmproj-BF16.gguf --image-min-tokens 1024 --image-max-tokens 4096 \
    --n-gpu-layers all -b 2048 -ub 512 --flash-attn on --ctx-size 67584 --cache-type-k q8_0 \
    --cache-type-v q8_0 --parallel 2 --port 9931 --metrics --jinja --spec-type draft-mtp \
    --spec-draft-n-max 4 --spec-draft-p-min 0 >> "$DEV/llama-server-9931.log" 2>&1 < /dev/null &
fi
for i in $(seq 600); do
  if curl -s -m 3 127.0.0.1:9931/health | grep -q '"ok"'; then echo "chandra-down: Qwen healthy after ${i}s"; exit 0; fi
  sleep 1
done
echo "chandra-down: Qwen not healthy after 600 s; see $DEV/llama-server-9931.log" >&2
exit 1
