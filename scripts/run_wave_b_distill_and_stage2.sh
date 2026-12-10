#!/usr/bin/env bash
# Sequential Wave B Pipeline on 2x NVIDIA H100 NVL 94GB (188 GB VRAM, NV12 600 GB/s):
#   Precondition: BOTH GPU 0 (VME-A3B) and GPU 1 (QVăn Stage 1) MUST be finished & VRAM idle!
#   Step 1: Exclusive vLLM `-tp 2` serving `Qwen/Qwen3.5-122B-A10B-FP8` (~122 GB weights, ~66 GB KV cache)
#           -> Grounded <think> Nôm distillation (~10K verified samples) -> stop vLLM cleanly
#   Step 2: Exclusive vLLM `-tp 2` serving `/mnt/ramdisk/models/Qwen3.8-27B`
#           -> Self-Replay (~4K verified Vietnamese reasoning samples) -> stop vLLM cleanly
#   Step 3: Full 188 GB VRAM Stage 2 Unified DDP (`torchrun --nproc_per_node=2 -m train.stage2_multimodal_sft_ddp`)

set -euo pipefail

source /opt/dlami/nvme/.vme_env
TRAIN_VENV="/opt/dlami/nvme/venv"
VLLM_VENV="/opt/dlami/nvme/vllm_venv"
export HF_HOME=/mnt/ramdisk/hf_cache
export PYTHONPATH=/opt/dlami/nvme/QVan-30B
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_USE_FLASHINFER_SAMPLER=0

ensure_vllm_venv() {
  if [ ! -x "${VLLM_VENV}/bin/vllm" ]; then
    echo "[SETUP] Creating isolated vLLM venv at ${VLLM_VENV} (zero impact on ${TRAIN_VENV})..."
    python3 -m venv "${VLLM_VENV}"
    "${VLLM_VENV}/bin/pip" install --upgrade pip
    "${VLLM_VENV}/bin/pip" install --upgrade vllm
  fi
  echo "[OK] Isolated vLLM binary ready: $(${VLLM_VENV}/bin/vllm --version 2>/dev/null || echo installed)"
}

DATA_DIR="${DATA_DIR:-/mnt/ramdisk/qvan_data}"
LOG_DIR="${LOG_DIR:-/opt/dlami/nvme/logs}"
STAGE1_FINAL="${STAGE1_FINAL:-/opt/dlami/nvme/outputs/qvan_stage1/final}"
STAGE2_OUT="${STAGE2_OUT:-/opt/dlami/nvme/outputs/qvan_stage2}"
TEACHER_MODEL="${TEACHER_MODEL:-/mnt/ramdisk/models/Qwen3.5-122B-A10B-FP8}"
if [ ! -d "$TEACHER_MODEL" ]; then
  TEACHER_MODEL="Qwen/Qwen3.5-122B-A10B-FP8"
fi
BASE_LLM="${BASE_LLM:-/mnt/ramdisk/models/Qwen3.8-27B}"
AUDIO_ENC="${AUDIO_ENC:-/mnt/ramdisk/models/PhoWhisper-large}"
TARGET_NOM="${TARGET_NOM:-12000}"
TARGET_REPLAY="${TARGET_REPLAY:-6000}"
CONCURRENCY="${CONCURRENCY:-48}"

mkdir -p "$LOG_DIR" "$STAGE2_OUT"
cd /opt/dlami/nvme/QVan-30B

assert_gpus_idle() {
  local mems
  mems=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  for m in $mems; do
    if [ "$m" -gt 2000 ]; then
      echo "[ERROR] Refusing to start: a GPU still holds ${m} MiB VRAM! Wait until GPU 0 & GPU 1 finish." >&2
      exit 1
    fi
  done
  echo "[OK] Both H100 GPUs are idle (<2000 MiB used). Full 188 GB VRAM available."
}

wait_vllm_ready() {
  local port="$1"
  local pid="$2"
  echo "[WAIT] Waiting for vLLM on port ${port} (pid=${pid})..."
  for i in $(seq 1 180); do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "[ERROR] vLLM process ${pid} exited prematurely! Check logs." >&2
      exit 1
    fi
    if curl -fsS "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1; then
      echo "[OK] vLLM port ${port} is ready after $((i * 5))s."
      return 0
    fi
    sleep 5
  done
  echo "[ERROR] Timed out waiting for vLLM on port ${port}." >&2
  exit 1
}

stop_vllm_and_verify_zero_vram() {
  local pid="$1"
  echo "[STOP] Stopping vLLM pid=${pid} and releasing 188 GB VRAM..."
  kill -TERM "$pid" 2>/dev/null || true
  sleep 8
  pkill -f "vllm serve" 2>/dev/null || true
  pkill -f "vllm.entrypoints" 2>/dev/null || true
  sleep 5
  for attempt in $(seq 1 12); do
    local max_used=0
    for m in $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); do
      if [ "$m" -gt "$max_used" ]; then max_used="$m"; fi
    done
    if [ "$max_used" -lt 2000 ]; then
      echo "[OK] VRAM cleanly released (max_used=${max_used} MiB)."
      return 0
    fi
    sleep 5
  done
  echo "[ERROR] GPUs did not release VRAM cleanly after stopping vLLM!" >&2
  nvidia-smi
  exit 1
}

assert_gpus_idle
ensure_vllm_venv

# --- Step 1: Offline Grounded <think> Nôm Distillation via Qwen3.5-122B-A10B-FP8 (-tp 2) ---
echo "=== [STEP 1/3] Grounded <think> Distillation (${TEACHER_MODEL}, -tp 2) ==="
"${VLLM_VENV}/bin/vllm" serve "$TEACHER_MODEL" \
  --tensor-parallel-size 2 \
  --disable-custom-all-reduce \
  --max-model-len 8192 \
  --max-num-seqs 128 \
  --language-model-only \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  --host 127.0.0.1 \
  --port 8010 \
  > "$LOG_DIR/vllm_teacher_122b.log" 2>&1 &
VLLM_TEACHER_PID=$!
trap 'kill -TERM $VLLM_TEACHER_PID 2>/dev/null || true' EXIT

wait_vllm_ready 8010 "$VLLM_TEACHER_PID"

"${TRAIN_VENV}/bin/python3" -m data_pipeline.distill_qvan_think \
  --mode distill_nom \
  --data-dir "$DATA_DIR" \
  --api-base http://127.0.0.1:8010/v1 \
  --model "$TEACHER_MODEL" \
  --target-nom-samples "$TARGET_NOM" \
  --concurrency "$CONCURRENCY" 2>&1 | tee "$LOG_DIR/distill_nom_think.log"

stop_vllm_and_verify_zero_vram "$VLLM_TEACHER_PID"
trap - EXIT

# --- Step 2: Base Qwen3.8-27B Self-Replay (-tp 2, auto-skipped if already >= TARGET_REPLAY) ---
EXISTING_REPLAY=0
for rf in "${DATA_DIR}/qvan_self_replay_train.jsonl" "${DATA_DIR}/qvan_self_replay_qwen4_train.jsonl"; do
  if [ -f "$rf" ]; then
    EXISTING_REPLAY=$((EXISTING_REPLAY + $(wc -l < "$rf")))
  fi
done
if [ "$EXISTING_REPLAY" -ge "$TARGET_REPLAY" ]; then
  echo "=== [STEP 2/3] SKIP Self-Replay (already have ${EXISTING_REPLAY}/${TARGET_REPLAY} verified samples!) ==="
else
  echo "=== [STEP 2/3] Qwen3.8-27B Self-Replay Generation (-tp 2, existing=${EXISTING_REPLAY}) ==="
  "${VLLM_VENV}/bin/vllm" serve "$BASE_LLM" \
    --tensor-parallel-size 2 \
    --disable-custom-all-reduce \
    --max-model-len 8192 \
    --max-num-seqs 128 \
    --language-model-only \
    --gpu-memory-utilization 0.88 \
    --enable-prefix-caching \
    --host 127.0.0.1 \
    --port 8011 \
    > "$LOG_DIR/vllm_self_replay_27b.log" 2>&1 &
  VLLM_REPLAY_PID=$!
  trap 'kill -TERM $VLLM_REPLAY_PID 2>/dev/null || true' EXIT

  wait_vllm_ready 8011 "$VLLM_REPLAY_PID"

  "${TRAIN_VENV}/bin/python3" -m data_pipeline.distill_qvan_think \
    --mode self_replay \
    --data-dir "$DATA_DIR" \
    --api-base http://127.0.0.1:8011/v1 \
    --model "$BASE_LLM" \
    --target-replay-samples "$TARGET_REPLAY" \
    --concurrency "$CONCURRENCY" 2>&1 | tee "$LOG_DIR/self_replay_27b.log"

  stop_vllm_and_verify_zero_vram "$VLLM_REPLAY_PID"
  trap - EXIT
fi

# --- Step 3: Stage 2 Unified 2xH100 DDP Multimodal SFT (Full 188 GB VRAM) ---
echo "=== [STEP 3/3] Launching Stage 2 DDP Multimodal SFT ==="
"${TRAIN_VENV}/bin/torchrun" --nproc_per_node=2 -m train.stage2_multimodal_sft_ddp \
  --base-llm "$BASE_LLM" \
  --audio-encoder "$AUDIO_ENC" \
  --stage1-dir "$STAGE1_FINAL" \
  --data-dir "$DATA_DIR" \
  --output-dir "$STAGE2_OUT" \
  --max-steps 4000 \
  --grad-accum 8 \
  --lr 6e-5 \
  --lora-r 64 \
  --save-every 500 2>&1 | tee "$LOG_DIR/stage2_ddp.log"
