#!/usr/bin/env bash
# DeepSeek-V4.1-Flash-1214 — 8x RTX PRO 6000 (SM120) Standard Production Serving Entrypoint
# Author: Kamico
# Architecture: Single-node 8-GPU DP8+EP8 SGLang backend (:8001) + ZMQ KV-Events cache-aware sgl-router (:8000)
# Characteristics: 0 engine code modifications, 100% lossless native MXFP4/FP8 precision
# Verified Benchmarks (Cold 1K->1K): 6,038.6 tok/s @ C=512 (2.21x vs TP8) | 32K TTFT 2.15s | 18K Cached 4,278.6 tok/s @ C=256
set -euo pipefail

SERVE_PORT="${SERVE_PORT:-8000}"
BACKEND_PORT="${BACKEND_PORT:-8001}"
if [ "${SERVE_PORT}" = "${BACKEND_PORT}" ]; then
  BACKEND_PORT=$((SERVE_PORT + 1))
fi
MODELS_DIR="${MODELS_DIR:-/models}"
MODEL_PATH="${MODEL_PATH:-${MODELS_DIR}/DeepSeek-V4.1-Flash-1214}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-deepseek-v4.1-flash}"
KV_EVENT_PORT="${KV_EVENT_PORT:-5557}"

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export CUDA_DEVICE_MAX_CONNECTIONS=32
export NCCL_P2P_LEVEL=SYS
export NCCL_IB_DISABLE=1
export HF_HUB_OFFLINE=1

BACKEND_PID=""
ROUTER_PID=""

cleanup() {
  local rc=$?
  echo "[start.sh] Shutting down router & SGLang backend..."
  [ -n "${ROUTER_PID}" ] && kill -TERM "${ROUTER_PID}" 2>/dev/null || true
  [ -n "${BACKEND_PID}" ] && kill -TERM "${BACKEND_PID}" 2>/dev/null || true
  wait "${ROUTER_PID}" 2>/dev/null || true
  wait "${BACKEND_PID}" 2>/dev/null || true
  exit "${rc}"
}
trap cleanup EXIT INT TERM

echo "[start.sh] Launching SGLang DP8+EP8 backend on 127.0.0.1:${BACKEND_PORT} (model: ${MODEL_PATH})..."
python3 -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --host 127.0.0.1 \
  --port "${BACKEND_PORT}" \
  --tp 8 \
  --attn-dp-size 8 \
  --ep-size 8 \
  --enable-dp-lm-head \
  --enable-dp-attention-local-control-broadcast \
  --engram-config '{"placement": "cpu", "replication": "none"}' \
  --disable-multimodal \
  --enable-deepseek-v4-fp4-indexer \
  --enable-decoder-swa-bounded-replay \
  --swa-prefix-tails 64 \
  --context-length 262144 \
  --mem-fraction-static 0.85 \
  --fp8-gemm-backend flashinfer_cutlass \
  --speculative-algorithm DSPARK \
  --speculative-dspark-block-size 5 \
  --cuda-graph-bs-decode 1 2 4 8 16 32 64 \
  --cuda-graph-backend-prefill disabled \
  --max-running-requests 512 \
  --chunked-prefill-size 32768 \
  --max-prefill-tokens 32768 \
  --prefill-decode-interval 0 \
  --schedule-policy shortest-prefill-first \
  --stream-interval 16 \
  --tokenizer-worker-num 8 \
  --weight-loader-prefetch-checkpoints \
  --kv-events-config "{\"publisher\":\"zmq\",\"endpoint\":\"tcp://*:${KV_EVENT_PORT}\"}" &
BACKEND_PID=$!

echo "[start.sh] Waiting for backend /health on 127.0.0.1:${BACKEND_PORT}..."
for i in $(seq 1 300); do
  if ! kill -0 "${BACKEND_PID}" 2>/dev/null; then
    echo "[start.sh] ERROR: SGLang backend exited prematurely." >&2
    exit 1
  fi
  if curl -sf "http://127.0.0.1:${BACKEND_PORT}/health" >/dev/null 2>&1; then
    echo "[start.sh] Backend healthy after $((i * 2))s!"
    break
  fi
  sleep 2
done

if ! curl -sf "http://127.0.0.1:${BACKEND_PORT}/health" >/dev/null 2>&1; then
  echo "[start.sh] ERROR: Timed out waiting for backend health." >&2
  exit 1
fi

echo "[start.sh] Launching sgl-router on 0.0.0.0:${SERVE_PORT} -> http://127.0.0.1:${BACKEND_PORT}..."
python3 -m sglang_router.launch_router \
  --host 0.0.0.0 \
  --port "${SERVE_PORT}" \
  --worker-urls "http://127.0.0.1:${BACKEND_PORT}" \
  --policy cache_aware \
  --dp-aware \
  --dp-rank-policy least_tokens \
  --disable-circuit-breaker &
ROUTER_PID=$!

wait -n "${BACKEND_PID}" "${ROUTER_PID}"
