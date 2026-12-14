#!/usr/bin/env bash
set -euo pipefail

# Launch Qwen3.5-9B OpenAI-compatible vLLM server (multimodal + reasoning + tool calling).
# Override any default via environment variables before running.

source /ssd/yzh/envs/activate_infer.sh

MODEL_PATH="${MODEL_PATH:-/ssd/yzh/models/Qwen3.5-9B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3.5-9B}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
GPU_IDS="${GPU_IDS:-0}"
TP_SIZE="${TP_SIZE:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
LOG_DIR="${LOG_DIR:-/ssd/yzh/sac/logs}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/vllm_${SERVED_MODEL_NAME}_p${PORT}.log}"
PID_FILE="${PID_FILE:-${LOG_DIR}/vllm_${SERVED_MODEL_NAME}_p${PORT}.pid}"

mkdir -p "${LOG_DIR}"

if curl -sf "http://${HOST}:${PORT}/health" >/dev/null 2>&1; then
  echo "vLLM is already healthy on http://${HOST}:${PORT}"
  exit 0
fi

export CUDA_VISIBLE_DEVICES="${GPU_IDS}"

nohup vllm serve "${MODEL_PATH}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --tensor-parallel-size "${TP_SIZE}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  > "${LOG_FILE}" 2>&1 < /dev/null &

PID=$!
echo "${PID}" > "${PID_FILE}"
echo "Started vLLM (PID=${PID}) on GPU=${GPU_IDS} http://${HOST}:${PORT} log=${LOG_FILE}"
