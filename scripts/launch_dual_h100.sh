#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# Dual-H100 NVL Independent Launcher (`QVăn-30B` on Card 0 + `QVăn-35B` on Card 1)
# NO cross-GPU FSDP — each card runs its own NUMA-pinned process inside `tmux`
# with full persistent logs and adapter/projector-only checkpointing.
#
# Usage:
#   bash scripts/launch_dual_h100.sh bootstrap       # Upgrade ALL packages to latest + build llama.cpp Qwen4
#   bash scripts/launch_dual_h100.sh download-models # Download Qwen3.8-27B, Qwen4-35B-A3B, PhoWhisper, VieNeu-TTS
#   bash scripts/launch_dual_h100.sh prepare-data    # Run scripts/prepare_clean_data.py in tmux
#   bash scripts/launch_dual_h100.sh dry-run         # Run 10-step VRAM/NUMA smoke test on BOTH cards in tmux
#   bash scripts/launch_dual_h100.sh train-full      # Launch full 4-stage parallel training on Card 0 & Card 1 in tmux
# =============================================================================

MODE="${1:-dry-run}"
REPO_DIR="${REPO_DIR:-/opt/dlami/nvme/QVan-30B}"
WORK_ROOT="/home/nvidia/qvan_heritage_work"
LOG_DIR="/opt/dlami/nvme/logs"
PY="/opt/dlami/nvme/venv/bin/python"
PIP="/opt/dlami/nvme/venv/bin/pip"

detect_gpu_numa() {
  local GPU_IDX="$1"
  local BUS_ID
  BUS_ID="$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i "$GPU_IDX" 2>/dev/null | tr 'A-Z' 'a-z' | sed 's/^00000000:/0000:/')"
  if [ -n "$BUS_ID" ] && [ -f "/sys/bus/pci/devices/${BUS_ID}/numa_node" ]; then
    local NODE
    NODE="$(cat "/sys/bus/pci/devices/${BUS_ID}/numa_node")"
    if [ "$NODE" -ge 0 ] 2>/dev/null; then
      echo "$NODE"
      return
    fi
  fi
  echo "0"
}

run_bootstrap() {
  echo "[$(date -u +%FT%TZ)] === BOOTSTRAP & LATEST PACKAGE UPGRADE (2× H100 NVL) ==="
  nvidia-smi --query-gpu=index,name,memory.total,pci.bus_id,driver_version --format=csv
  numactl --hardware || true
  free -h
  df -h

  sudo mkdir -p "$WORK_ROOT" /opt/dlami
  sudo chown -R "$(id -u):$(id -g)" "$WORK_ROOT"
  if [ ! -e /opt/dlami/nvme ]; then
    sudo ln -s "$WORK_ROOT" /opt/dlami/nvme
  fi
  mkdir -p /opt/dlami/nvme/{runs,packaged,eval_reports,hf_cache,logs,tmp,pip_cache,qvan_clean_data}

  # Mount 420 GiB tmpfs RAM disk on NUMA node 1 (if 2+ NUMA nodes) so NUMA node 0
  # stays 100% free & local for GPU0/GPU1 DMA + QVăn-35B's 41 GB pinned PLE table!
  sudo mkdir -p /mnt/ramdisk
  if ! mountpoint -q /mnt/ramdisk; then
    if numactl --hardware 2>/dev/null | grep -q "available: 2 nodes"; then
      sudo mount -t tmpfs -o size=420G,mpol=bind:1 tmpfs /mnt/ramdisk
    else
      sudo mount -t tmpfs -o size=420G tmpfs /mnt/ramdisk
    fi
  fi
  sudo chown -R "$(id -u):$(id -g)" /mnt/ramdisk
  mkdir -p /mnt/ramdisk/models

  sudo DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a apt-get update -qq
  sudo DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a apt-get install -y -qq \
    tmux numactl git cmake ninja-build build-essential libsndfile1 ffmpeg rsync \
    libcurl4-openssl-dev curl python3-venv python3-dev

  export HF_HOME=/opt/dlami/nvme/hf_cache
  export PIP_CACHE_DIR=/opt/dlami/nvme/pip_cache
  export TMPDIR=/opt/dlami/nvme/tmp

  if [ ! -x "$PIP" ]; then
    rm -rf /opt/dlami/nvme/venv
    python3 -m venv /opt/dlami/nvme/venv
  fi
  "$PIP" install -q --upgrade pip setuptools wheel ninja packaging

  # Ensure CUDA toolkit is in PATH if installed under /usr/local/cuda*
  for cdir in /usr/local/cuda /usr/local/cuda-13* /usr/local/cuda-12*; do
    if [ -x "$cdir/bin/nvcc" ]; then
      export CUDA_HOME="$cdir"
      export PATH="$cdir/bin:$PATH"
      break
    fi
  done

  # Upgrade ALL core ML & audio packages to LATEST available versions (pure-Python / wheel packages first!)
  "$PIP" install -q --upgrade torch torchvision torchaudio

  "$PIP" install -q --upgrade \
    "transformers" "peft" "accelerate" "datasets" "huggingface_hub[hf_xet]" \
    "bitsandbytes" "silero-vad" "soundfile" "scipy" "librosa" "pillow" \
    "einops" "timm" "pyyaml" "tqdm" "pytest" "httpx" "triton" \
    "flash-linear-attention" "hf_transfer"

  "$PIP" install -q --upgrade "vieneu" || echo "WARN: vieneu optional install skipped."

  # Ensure transformers has `qwen4_moe` support; if PyPI version doesn't yet, upgrade from HF git main
  if ! "$PY" -c "from transformers.models import qwen4_moe" 2>/dev/null; then
    echo "Installing latest transformers from GitHub main for native Qwen4-35B-A3B support..."
    "$PIP" install -q --upgrade "git+https://github.com/huggingface/transformers.git"
  fi

  # Optional CUDA-compiled Hopper kernels (isolated so failures never block core packages)
  if command -v nvcc >/dev/null 2>&1; then
    TORCH_CUDA_ARCH_LIST="9.0" "$PIP" install -q --upgrade causal-conv1d --no-build-isolation || true
    TORCH_CUDA_ARCH_LIST="9.0" "$PIP" install -q --upgrade flash-attn --no-build-isolation || \
      echo "WARN: flash-attn build skipped; PyTorch cuDNN/FlashAttention SDPA active."
  else
    echo "INFO: nvcc not in PATH; skipping source build of flash-attn/causal-conv1d (PyTorch 2.16 cuDNN FlashAttention SDPA active)."
  fi

  # Build latest llama.cpp (with Qwen4 support) for CUDA sm_90
  if [ ! -d /opt/dlami/nvme/llama.cpp ]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp /opt/dlami/nvme/llama.cpp
  else
    git -C /opt/dlami/nvme/llama.cpp pull --ff-only || true
  fi
  cmake -S /opt/dlami/nvme/llama.cpp -B /opt/dlami/nvme/llama.cpp/build \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=90 -DLLAMA_CURL=ON -G Ninja
  cmake --build /opt/dlami/nvme/llama.cpp/build -j 64 \
    --target llama-server llama-quantize llama-imatrix llama-gguf-split llama-cli

  # Clone ISTA-DASLab GSQ & RCO repos for reference / native optimization
  [ -d /opt/dlami/nvme/GSQ ] || git clone --depth 1 https://github.com/IST-DASLab/GSQ /opt/dlami/nvme/GSQ || true
  [ -d /opt/dlami/nvme/RCO ] || git clone --depth 1 https://github.com/IST-DASLab/RCO /opt/dlami/nvme/RCO || true

  # Print exact verified versions
  "$PY" -c '
import importlib
for m in ["torch", "transformers", "peft", "accelerate", "datasets", "bitsandbytes", "silero_vad", "flash_attn", "fla", "triton", "vieneu"]:
    try:
        mod = importlib.import_module(m)
        print(f"VERSION {m}: {getattr(mod, \"__version__\", \"installed\")}")
    except Exception as e:
        print(f"VERSION {m}: unavailable ({e})")
import torch
print("CUDA available:", torch.cuda.is_available(), "count:", torch.cuda.device_count())
try:
    from transformers.models import qwen4_moe
    print("QWEN4_MOE_SUPPORT: OK")
except Exception as e:
    print("QWEN4_MOE_SUPPORT: MISSING", e)
'
  echo "[$(date -u +%FT%TZ)] === BOOTSTRAP COMPLETE ==="
}

run_download_models() {
  mkdir -p "$LOG_DIR" /mnt/ramdisk/models
  tmux kill-session -t qvan_dl 2>/dev/null || true
  tmux new-session -d -s qvan_dl "bash -lc '
    set -euo pipefail
    export HF_HOME=/opt/dlami/nvme/hf_cache
    export HF_HUB_ENABLE_HF_TRANSFER=1
    $PY -c \"
from huggingface_hub import snapshot_download
for repo, dest in [
    (\\\"Qwen/Qwen3.8-27B\\\", \\\"/mnt/ramdisk/models/Qwen3.8-27B\\\"),
    (\\\"Qwen/Qwen4-35B-A3B\\\", \\\"/mnt/ramdisk/models/Qwen4-35B-A3B\\\"),
    (\\\"vinai/PhoWhisper-large\\\", \\\"/mnt/ramdisk/models/PhoWhisper-large\\\"),
    (\\\"pnnbao-ump/VieNeu-TTS-v3-Turbo\\\", \\\"/mnt/ramdisk/models/VieNeu-TTS-v3-Turbo\\\"),
]:
    print(f\\\"=== Downloading {repo} -> {dest} ===\\\", flush=True)
    snapshot_download(repo_id=repo, local_dir=dest, max_workers=16)
    print(f\\\"=== DONE {repo} ===\\\", flush=True)
\"
  ' 2>&1 | tee $LOG_DIR/download_models.log"
  echo "Started tmux session [qvan_dl] -> $LOG_DIR/download_models.log"
}

run_prepare_data() {
  mkdir -p "$LOG_DIR"
  tmux kill-session -t qvan_data 2>/dev/null || true
  tmux new-session -d -s qvan_data "bash -lc '
    set -euo pipefail
    cd $REPO_DIR
    export PYTHONPATH=$REPO_DIR
    export HF_HOME=/opt/dlami/nvme/hf_cache
    $PY scripts/prepare_clean_data.py --out-dir /opt/dlami/nvme/qvan_clean_data
  ' 2>&1 | tee $LOG_DIR/prepare_clean_data.log"
  echo "Started tmux session [qvan_data] -> $LOG_DIR/prepare_clean_data.log"
}

launch_cards() {
  local EXTRA_ARGS="$1"
  local TAG="$2"
  local NUMA0 NUMA1
  NUMA0="$(detect_gpu_numa 0)"
  NUMA1="$(detect_gpu_numa 1)"
  mkdir -p "$LOG_DIR"

  echo "Detected GPU NUMA mapping: GPU 0 -> NUMA node $NUMA0 | GPU 1 -> NUMA node $NUMA1"
  tmux kill-session -t "qvan30b_card0" 2>/dev/null || true
  tmux kill-session -t "qvan35b_card1" 2>/dev/null || true

  tmux new-session -d -s "qvan30b_card0" "bash -lc '
    set -euo pipefail
    cd $REPO_DIR
    export PYTHONPATH=$REPO_DIR
    export HF_HOME=/opt/dlami/nvme/hf_cache
    export CUDA_VISIBLE_DEVICES=0
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export TRITON_DEFAULT_FP_FUSION=1
    export OMP_NUM_THREADS=16
    numactl --cpunodebind=$NUMA0 --membind=$NUMA0 \
      $PY scripts/train_qvan30b.py --config configs/qvan30b_card0.yaml $EXTRA_ARGS
  ' 2>&1 | tee $LOG_DIR/qvan30b_card0_${TAG}.log"

  tmux new-session -d -s "qvan35b_card1" "bash -lc '
    set -euo pipefail
    cd $REPO_DIR
    export PYTHONPATH=$REPO_DIR
    export HF_HOME=/opt/dlami/nvme/hf_cache
    export CUDA_VISIBLE_DEVICES=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export TRITON_DEFAULT_FP_FUSION=1
    export OMP_NUM_THREADS=16
    numactl --cpunodebind=$NUMA1 --membind=$NUMA1 \
      $PY scripts/train_qvan35b.py --config configs/qvan35b_card1.yaml $EXTRA_ARGS
  ' 2>&1 | tee $LOG_DIR/qvan35b_card1_${TAG}.log"

  echo "Launched dual-card tmux sessions:"
  echo "  Card 0 (NUMA $NUMA0): tmux attach -t qvan30b_card0 | log: $LOG_DIR/qvan30b_card0_${TAG}.log"
  echo "  Card 1 (NUMA $NUMA1): tmux attach -t qvan35b_card1 | log: $LOG_DIR/qvan35b_card1_${TAG}.log"
}

case "$MODE" in
  bootstrap)
    run_bootstrap
    ;;
  download-models)
    run_download_models
    ;;
  prepare-data)
    run_prepare_data
    ;;
  dry-run)
    launch_cards "--stage all --dry-run-steps 10" "dryrun10"
    ;;
  train-full)
    launch_cards "--stage all" "full"
    ;;
  *)
    echo "Unknown mode: $MODE (expected: bootstrap | download-models | prepare-data | dry-run | train-full)"
    exit 1
    ;;
esac
