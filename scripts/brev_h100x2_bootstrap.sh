#!/usr/bin/env bash
set -euo pipefail

# Wave 0 Bootstrap for Brev Launchpad dmz.h100x2.pcie (2x H100 94-96GB, 1TB RAM, 128 vCPU, 2TB Disk)
echo "[$(date -u +%FT%TZ)] === WAVE 0 BOOTSTRAP START ==="
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
free -h
df -h

# 1. Pick largest writable filesystem (>=500GB free) and symlink /opt/dlami/nvme to it
BEST_MNT=$(df -BG --output=avail,target | tail -n +2 | sort -rn | awk '$2 != "/dev" && $2 != "/run" && $2 != "/sys" {print $2; exit}')
WORK_ROOT="${BEST_MNT%/}/vme_qvan_work"
sudo mkdir -p "$WORK_ROOT" /opt/dlami
sudo chown -R "$(id -u):$(id -g)" "$WORK_ROOT"
if [ ! -e /opt/dlami/nvme ]; then
  sudo ln -s "$WORK_ROOT" /opt/dlami/nvme
fi
mkdir -p /opt/dlami/nvme/{checkpoints,qvan_checkpoints,eval_reports,hf_cache,logs,tmp,pip_cache}

# 2. Mount 500 GiB tmpfs RAM disk out of 1 TB system RAM
sudo mkdir -p /mnt/ramdisk
if ! mountpoint -q /mnt/ramdisk; then
  sudo mount -t tmpfs -o size=500G tmpfs /mnt/ramdisk
fi
sudo chown -R "$(id -u):$(id -g)" /mnt/ramdisk
mkdir -p /mnt/ramdisk/{models,qvan_data,fonts}
df -h /mnt/ramdisk /opt/dlami/nvme

# 3. System deps (tmux, cmake, ninja, libsndfile, ffmpeg, rsync)
sudo apt-get update -qq
sudo apt-get install -y -qq tmux git cmake ninja-build build-essential libsndfile1 ffmpeg rsync libcurl4-openssl-dev curl

# 4. Python venv on NVMe with Hopper sm_90 fused kernels
export HF_HOME=/opt/dlami/nvme/hf_cache
export PIP_CACHE_DIR=/opt/dlami/nvme/pip_cache
export TMPDIR=/opt/dlami/nvme/tmp
if [ ! -x /opt/dlami/nvme/venv/bin/python ]; then
  python3 -m venv /opt/dlami/nvme/venv
fi
PY=/opt/dlami/nvme/venv/bin/python
PIP=/opt/dlami/nvme/venv/bin/pip
"$PIP" install -q --upgrade pip setuptools wheel ninja packaging

# Core ML stack — upgrade ALL relevant libraries to latest versions for Hopper H100 speed
"$PIP" install -q --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128 || \
  "$PIP" install -q --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126 || \
  "$PIP" install -q --upgrade torch torchvision torchaudio
"$PIP" install -q --upgrade "transformers>=5.0.0" "peft>=0.15.0" "accelerate>=1.0.0" "datasets>=3.0.0" \
  "huggingface_hub[hf_xet]" "jinja2>=3.1.6" bitsandbytes soundfile scipy librosa pillow \
  einops timm open-clip-torch httpx pyyaml tqdm pytest fastapi uvicorn nvidia-modelopt \
  flash-linear-attention triton

# Hopper sm_90 Mamba-2 fused kernels (latest) for Phase 1 VME-A3B-Large-1.1
TORCH_CUDA_ARCH_LIST="9.0" "$PIP" install -q --upgrade --no-build-isolation causal-conv1d || true
MAMBA_SKIP_CUDA_BUILD=TRUE "$PIP" install -q --upgrade --no-build-isolation mamba-ssm || true

# Print verified installed versions
"$PY" -c '
import importlib
for m in ["torch", "transformers", "peft", "accelerate", "datasets", "triton", "bitsandbytes", "modelopt", "causal_conv1d", "mamba_ssm", "fla"]:
    try:
        mod = importlib.import_module(m)
        ver = getattr(mod, "__version__", "installed")
        print(f"VERSION {m}: {ver}")
    except Exception as e:
        print(f"VERSION {m}: unavailable ({e})")
'

# 5. Build llama.cpp CUDA sm_90 on 128 vCPU (< 60s)
if [ ! -x /opt/dlami/nvme/llama.cpp/build/bin/llama-server ]; then
  if [ ! -d /opt/dlami/nvme/llama.cpp ]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp /opt/dlami/nvme/llama.cpp
  fi
  cmake -S /opt/dlami/nvme/llama.cpp -B /opt/dlami/nvme/llama.cpp/build \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=90 -DLLAMA_CURL=ON -G Ninja
  cmake --build /opt/dlami/nvme/llama.cpp/build -j 64 --target llama-server llama-quantize llama-cli
fi

# 6. Download NomNaTong (MIT) + TKYKmori Minh-Nguyen & Gothic-Nguyen (SIL OFL 1.1) for multi-style Chữ Nôm OCR
curl -sL -o /mnt/ramdisk/fonts/NomNaTong-Regular.ttf \
  "https://github.com/nomfoundation/font/raw/master/NomNaTong-Regular.ttf" || true
curl -sL -o /mnt/ramdisk/fonts/Minh-Nguyen-Regular.ttf \
  "https://raw.githubusercontent.com/TKYKmori/Minh-Nguyen/main/Minh%20Nguyen%20Regular.ttf" || true
curl -sL -o /mnt/ramdisk/fonts/Minh-Nguyen-Bold.ttf \
  "https://raw.githubusercontent.com/TKYKmori/Minh-Nguyen/main/Minh%20Nguyen%20Bold.ttf" || true
curl -sL -o /mnt/ramdisk/fonts/Minh-Nguyen-Light.ttf \
  "https://raw.githubusercontent.com/TKYKmori/Minh-Nguyen/main/Minh%20Nguyen%20Light.ttf" || true
curl -sL -o /mnt/ramdisk/fonts/Gothic-Nguyen-Regular.ttf \
  "https://raw.githubusercontent.com/TKYKmori/Gothic-Nguyen/main/Gothic%20Nguyen%20Regular.ttf" || true
ls -lh /mnt/ramdisk/fonts/ || true

echo "[$(date -u +%FT%TZ)] === WAVE 0 BOOTSTRAP COMPLETE ==="
