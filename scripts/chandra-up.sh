#!/usr/bin/env bash
# Switch the GPU to Chandra: stop the Qwen llama-server (:9931) if it runs, then start Chandra 2
# on vLLM (127.0.0.1:30114, detached, offline, local weights) and wait until it answers.
#   scripts/chandra-up.sh            # start (tuned defaults below)
#   CHANDRA_GPU_UTIL=0.85 CHANDRA_MAX_SEQS=16 scripts/chandra-up.sh   # override
#   other overrides: CHANDRA_MAX_LEN CHANDRA_KV_DTYPE CHANDRA_QUANT CHANDRA_BATCH_TOKENS
#                    CHANDRA_MAX_PIXELS CHANDRA_EXTRA_ARGS CHANDRA_PREFIX_CACHE
# Log: ~/dev/chandra-server-30114.log   PID: ~/.cache/paperparse/chandra/vllm.pid
# Undo: scripts/chandra-down.sh (stops Chandra, restarts Qwen).
set -euo pipefail
umask 077

W=/home/dimi/dev/paperparse-recovery/pkg114-work      # env-chandra-2 + weights (PKG-114)
ENV=$W/env-chandra-2
MODEL=$W/weights/chandra-2/vlm
PORT=${CHANDRA_PORT:-30114}
LOG=${CHANDRA_LOG:-$HOME/dev/chandra-server-30114.log}
STATE=$HOME/.cache/paperparse/chandra
PIDF=$STATE/vllm.pid
# tuned on the RTX (24.5 GB) with Qwen stopped, see RUN-STATE "Chandra pipeline v1"
GPU_UTIL=${CHANDRA_GPU_UTIL:-0.85}   # 0.90 and 0.92 hit CUDA OOM at 32 concurrent pages
MAX_SEQS=${CHANDRA_MAX_SEQS:-32}   # 64 (+8 % pages/min) failed the heading-F1 gate (-1.3 %)
MAX_LEN=${CHANDRA_MAX_LEN:-18000}
# fp8 weights (online) + fp8 KV cache: 14.1 vs 9.45 pages/min, quality within the gate on the
# 60 Opus-gold pages (RUN-STATE "Chandra speed tuning"). The page-cache key records this serving
# profile (ocr.Settings.serving); CHANDRA_QUANT=none CHANDRA_KV_DTYPE=auto restores bf16 serving,
# then pass a matching Settings(serving=...) or the cache will mix outputs.
KV_DTYPE=${CHANDRA_KV_DTYPE:-fp8}           # auto = bf16
QUANT=${CHANDRA_QUANT:-fp8}                 # none = bf16 weights
[ "$QUANT" = none ] && QUANT=
BATCH_TOKENS=${CHANDRA_BATCH_TOKENS:-8192}
MAX_PIXELS=${CHANDRA_MAX_PIXELS:-6291456}
QARGS=(); [ -n "$QUANT" ] && QARGS=(--quantization "$QUANT")
# shellcheck disable=SC2206
EXTRA=(${CHANDRA_EXTRA_ARGS:-})             # extra vllm serve flags, word-split
# every page is a unique image, so prefix caching saves nothing in normal use (the client
# caches pages itself); CHANDRA_PREFIX_CACHE=1 turns it back on
PREFIX=--no-enable-prefix-caching
[ "${CHANDRA_PREFIX_CACHE:-0}" = 1 ] && PREFIX=--enable-prefix-caching

die() { echo "chandra-up: $*" >&2; exit 1; }
up() { curl -sf -m 3 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; }

[ -x "$ENV/bin/vllm" ] || die "vllm missing in $ENV"
[ -f "$MODEL/model.safetensors" ] || die "weights missing in $MODEL"
mkdir -p "$STATE" "$W/home" "$W/tmp"

if up; then echo "chandra-up: already up on :$PORT"; exit 0; fi

# 1. stop Qwen (it holds ~22.6 of 24.5 GB; Chandra cannot co-reside)
if pgrep -f 'llama-server .*--port 9931' >/dev/null; then
  echo "chandra-up: stopping Qwen llama-server on :9931"
  pkill -f 'llama-server .*--port 9931' || true
  for _ in $(seq 60); do pgrep -f 'llama-server .*--port 9931' >/dev/null || break; sleep 1; done
  pgrep -f 'llama-server .*--port 9931' >/dev/null && die "Qwen did not stop"
fi
for _ in $(seq 30); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  [ "${used:-99999}" -lt 2000 ] && break; sleep 1
done
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
[ "${free:-0}" -ge 20000 ] || die "only ${free} MiB GPU memory free; another GPU job is running"

# 2. start vLLM detached (same flags as the evaluated card, batching / memory tuned)
echo "chandra-up: starting vLLM (gpu util $GPU_UTIL, max seqs $MAX_SEQS, max len $MAX_LEN, kv $KV_DTYPE, quant ${QUANT:-none}) -> $LOG"
echo "=== $(date -Is) chandra-up gpu_util=$GPU_UTIL max_seqs=$MAX_SEQS max_len=$MAX_LEN kv=$KV_DTYPE quant=${QUANT:-none} batch_tokens=$BATCH_TOKENS max_pixels=$MAX_PIXELS $PREFIX ${EXTRA[*]}" >> "$LOG"
setsid nohup env -i HOME="$W/home" PATH="$ENV/bin:/usr/bin:/bin" LANG=C.UTF-8 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 \
  VLLM_DO_NOT_TRACK=1 DO_NOT_TRACK=1 PYTHONNOUSERSITE=1 TMPDIR="$W/tmp" OMP_NUM_THREADS=1 \
  "$ENV/bin/vllm" serve "$MODEL" --host 127.0.0.1 --port "$PORT" \
    --no-enforce-eager --max-num-seqs "$MAX_SEQS" --dtype bfloat16 --max-model-len "$MAX_LEN" \
    --max_num_batched_tokens "$BATCH_TOKENS" --gpu-memory-utilization "$GPU_UTIL" "$PREFIX" \
    --kv-cache-dtype "$KV_DTYPE" "${QARGS[@]}" "${EXTRA[@]}" \
    --mm-processor-kwargs "{\"min_pixels\": 3136, \"max_pixels\": $MAX_PIXELS}" --served-model-name chandra \
  >> "$LOG" 2>&1 < /dev/null &
echo $! > "$PIDF"

for i in $(seq 300); do
  if up; then echo "chandra-up: up on :$PORT after ${i}s (pid $(cat "$PIDF"))"; exit 0; fi
  kill -0 "$(cat "$PIDF")" 2>/dev/null || die "vLLM exited; see $LOG"
  sleep 1
done
die "vLLM not answering after 300 s; see $LOG"
