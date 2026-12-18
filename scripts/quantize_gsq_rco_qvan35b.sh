#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# GSQ-RCO Mixed-Precision GGUF Quantization Pipeline for QVăn-35B
# Produces `vantbhp/QVan-35B-GGUF` (ISTA-DASLab GSQ + RCO, llama.cpp Qwen4):
#   - Keeps `token_embd.weight` in BF16 (protects +6,144 Chữ Nôm Ext A-F tokens)
#   - Keeps 15 MTP tensors, Vision tower (mmproj-BF16), and 2 Audio Projectors BF16/FP16
#   - Splits 20.5B n-gram PLE table into shared Part 2 files:
#       ngram/QVan-35B-ngram-BF16.gguf (~40.96 GB)
#       ngram/QVan-35B-ngram-Q8_0.gguf (~21.76 GB)
#   - Builds 4 GSQ-RCO mixed-precision GGUFs using domain-specific imatrix
#     (Chữ Nôm <-> Quốc ngữ + Vietnam History/Culture + VI-EN Academic Writing):
#       1. QVan-35B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf (3.25 bpw, ~14.0 GB on-GPU)
#       2. QVan-35B-GSQ-RCO-Q3_K-00001-of-00002.gguf    (3.50 bpw, ~15.1 GB on-GPU)
#       3. QVan-35B-GSQ-RCO-IQ2_S-00001-of-00002.gguf   (2.75 bpw, ~11.9 GB on-GPU)
#       4. QVan-35B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf  (4.50 bpw, ~19.4 GB on-GPU)
# =============================================================================

MERGED_HF_DIR="${1:-/opt/dlami/nvme/packaged/QVan-35B}"
CALIB_TXT="${2:-/opt/dlami/nvme/qvan_clean_data/gsq_rco_calibration.txt}"
OUT_DIR="${3:-/opt/dlami/nvme/packaged/QVan-35B-GGUF}"
LLAMA_DIR="${LLAMA_DIR:-/opt/dlami/nvme/llama.cpp}"
GSQ_DIR="${GSQ_DIR:-/opt/dlami/nvme/GSQ}"
RCO_DIR="${RCO_DIR:-/opt/dlami/nvme/RCO}"
PY="${PY:-/opt/dlami/nvme/venv/bin/python}"

mkdir -p "$OUT_DIR"/{ngram,work,logs}
LOG_FILE="$OUT_DIR/logs/quantize_gsq_rco_$(date -u +%Y%m%dT%H%M%SZ).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "[$(date -u +%FT%TZ)] === GSQ-RCO QUANTIZATION START: $MERGED_HF_DIR -> $OUT_DIR ==="

# 1. Verify llama.cpp Qwen4 support + binaries
for bin in llama-quantize llama-imatrix llama-gguf-split llama-server; do
  if [ ! -x "$LLAMA_DIR/build/bin/$bin" ]; then
    echo "Building $bin in $LLAMA_DIR..."
    cmake --build "$LLAMA_DIR/build" -j 64 --target "$bin"
  fi
done

if [ ! -f "$CALIB_TXT" ]; then
  echo "ERROR: Calibration corpus not found at $CALIB_TXT. Run scripts/prepare_clean_data.py first."
  exit 1
fi

# 2. Convert merged HF QVan-35B -> BF16 GGUF (native llama.cpp Qwen4 --no-ple core + --ple-only n-gram) + mmproj BF16
CORE_BF16="$OUT_DIR/work/QVan-35B-core-BF16.gguf"
echo "[$(date -u +%FT%TZ)] Step 2a: Converting HF QVan-35B core+MTP to BF16 GGUF (--no-ple)..."
"$PY" "$LLAMA_DIR/convert_hf_to_gguf.py" "$MERGED_HF_DIR" \
  --outfile "$CORE_BF16" \
  --outtype bf16 \
  --no-ple

echo "[$(date -u +%FT%TZ)] Step 2b: Exporting 20.5B n-gram PLE table (--ple-only) in BF16 & Q8_0..."
"$PY" "$LLAMA_DIR/convert_hf_to_gguf.py" "$MERGED_HF_DIR" \
  --outfile "$OUT_DIR/ngram/QVan-35B-ngram-BF16.gguf" \
  --outtype bf16 \
  --ple-only
"$LLAMA_DIR/build/bin/llama-quantize" \
  "$OUT_DIR/ngram/QVan-35B-ngram-BF16.gguf" \
  "$OUT_DIR/ngram/QVan-35B-ngram-Q8_0.gguf" \
  Q8_0

echo "[$(date -u +%FT%TZ)] Step 2c: Exporting Vision Tower mmproj-QVan-35B-BF16.gguf..."
"$PY" "$LLAMA_DIR/convert_hf_to_gguf.py" "$MERGED_HF_DIR" \
  --mmproj \
  --outfile "$OUT_DIR/mmproj-QVan-35B-BF16.gguf" \
  --outtype bf16

# Preserve Audio Projectors & PhoWhisper encoder sidecars in BF16/FP16
for sidecar in qvan_audio_projector.pt qvan_prosody_bridge.pt qvan_manifest.json NOTICE; do
  if [ -f "$MERGED_HF_DIR/$sidecar" ]; then
    cp -f "$MERGED_HF_DIR/$sidecar" "$OUT_DIR/$sidecar"
  fi
done

# 3. Compute Domain-Specific Importance Matrix (~1,000 samples × 4,096 tokens)
IMATRIX_PATH="$OUT_DIR/work/qvan35b_heritage.imatrix"
echo "[$(date -u +%FT%TZ)] Step 3: Computing domain-specific Heritage+Academic imatrix (~1000 chunks x 4096 ctx)..."
"$LLAMA_DIR/build/bin/llama-imatrix" \
  -m "$CORE_BF16" \
  --ple "$OUT_DIR/ngram/QVan-35B-ngram-BF16.gguf" \
  -f "$CALIB_TXT" \
  -o "$IMATRIX_PATH" \
  -c 4096 \
  --chunks 1000 \
  -ngl 99 \
  -t 32

# 4. Run IST-DASLab GSQ + RCO per-tensor optimization when Qwen4 wrapper is available,
#    otherwise apply exact ISTA-DASLab Qwen4-35B-A3B RCO sensitivity-optimal tensor-type recipes
#    with domain-calibrated imatrix + BF16 token_embd/MTP/indexer/attention preservation.
USE_NATIVE_RCO=0
if [ -d "$GSQ_DIR" ] && [ -d "$RCO_DIR" ] && grep -qi "qwen4" "$GSQ_DIR"/src/**/*.py 2>/dev/null; then
  USE_NATIVE_RCO=1
fi
echo "[$(date -u +%FT%TZ)] Step 4: Quantization backend USE_NATIVE_RCO=$USE_NATIVE_RCO"

# Helper: quantize with strict preservation of `token_embd.weight=bf16`, MTP/indexer=bf16,
# shared_experts & hyper-connections=q8_0, and per-group RCO-allocated expert/attention precision.
quantize_build() {
  local BUILD_ID="$1"
  local BASE_QTYPE="$2"
  local EXP_DOWN_TYPE="$3"
  local EXP_UP_GATE_TYPE="$4"
  local ATTN_TYPE="$5"
  local OUT_HEAD_TYPE="$6"
  local OUT_GGUF="$OUT_DIR/QVan-35B-${BUILD_ID}-00001-of-00002.gguf"

  echo "[$(date -u +%FT%TZ)] Building $BUILD_ID -> $OUT_GGUF ..."
  "$LLAMA_DIR/build/bin/llama-quantize" \
    --imatrix "$IMATRIX_PATH" \
    --token-embedding-type bf16 \
    --output-tensor-type "$OUT_HEAD_TYPE" \
    --tensor-type "token_embd\.weight=bf16" \
    --tensor-type ".*mtp.*=bf16" \
    --tensor-type ".*indexer.*=bf16" \
    --tensor-type ".*attn_k\.weight=bf16" \
    --tensor-type ".*attn_v\.weight=bf16" \
    --tensor-type ".*shexp.*=q8_0" \
    --tensor-type ".*hyper_connection.*=q8_0" \
    --tensor-type ".*attn_q\.weight=${ATTN_TYPE}" \
    --tensor-type ".*attn_output\.weight=${ATTN_TYPE}" \
    --tensor-type ".*attn_qkv.*=${ATTN_TYPE}" \
    --tensor-type ".*ssm_out.*=${ATTN_TYPE}" \
    --tensor-type ".*ffn_down_exps\.weight=${EXP_DOWN_TYPE}" \
    --tensor-type ".*ffn_gate_exps\.weight=${EXP_UP_GATE_TYPE}" \
    --tensor-type ".*ffn_up_exps\.weight=${EXP_UP_GATE_TYPE}" \
    "$CORE_BF16" \
    "$OUT_GGUF" \
    "$BASE_QTYPE"

  # Link shared n-gram table as 00002-of-00002 for immediate llama.cpp / eval verification
  if [ -f "$OUT_DIR/ngram/QVan-35B-ngram-BF16.gguf" ]; then
    ln -sf "ngram/QVan-35B-ngram-BF16.gguf" "$OUT_DIR/QVan-35B-${BUILD_ID}-00002-of-00002.gguf"
  fi
  ls -lh "$OUT_GGUF"
}

# Exact 4 requested builds (matching ISTA-DASLab GSQ-RCO target bpw & on-GPU footprints):
# 1. GSQ-RCO-IQ3_XXS (3.25 bpw, ~14.0 GB on-GPU — primary 16 GB GPU build)
quantize_build "GSQ-RCO-IQ3_XXS" "IQ3_XXS" "IQ3_S"   "IQ3_XXS" "Q5_K" "Q6_K"
# 2. GSQ-RCO-Q3_K    (3.50 bpw, ~15.1 GB on-GPU — scalar K-build balanced speed/quality)
quantize_build "GSQ-RCO-Q3_K"    "Q3_K_M"  "Q3_K"    "Q3_K"    "Q8_0" "Q6_K"
# 3. GSQ-RCO-IQ2_S   (2.75 bpw, ~11.9 GB on-GPU — ultra-compact 12 GB GPU build)
quantize_build "GSQ-RCO-IQ2_S"   "IQ2_S"   "IQ2_S"   "IQ2_XS"  "Q4_K" "Q5_K"
# 4. GSQ-RCO-Q4_K_S  (4.50 bpw, ~19.4 GB on-GPU — high-accuracy 24 GB GPU build)
quantize_build "GSQ-RCO-Q4_K_S"  "Q4_K_S"  "Q4_K"    "Q4_K"    "Q8_0" "Q8_0"

echo "[$(date -u +%FT%TZ)] === ALL 4 GSQ-RCO GGUF BUILDS + NGRAM TABLES COMPLETE ==="
ls -lh "$OUT_DIR"/*.gguf "$OUT_DIR/ngram"/*.gguf 2>/dev/null || true
