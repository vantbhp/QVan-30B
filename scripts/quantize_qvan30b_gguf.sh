#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# Updated GGUF Quantization Pipeline for QVăn-30B (`vantbhp/QVan-30B-GGUF`)
# Preserves `token_embd.weight=bf16` (+6,144 Chữ Nôm Ext A-F tokens) & `mmproj-BF16`
# Uses domain-specific Heritage + Academic Writing imatrix.
# =============================================================================

MERGED_HF_DIR="${1:-/opt/dlami/nvme/packaged/QVan-30B}"
CALIB_TXT="${2:-/opt/dlami/nvme/qvan_clean_data/gsq_rco_calibration.txt}"
OUT_DIR="${3:-/opt/dlami/nvme/packaged/QVan-30B-GGUF}"
LLAMA_DIR="${LLAMA_DIR:-/opt/dlami/nvme/llama.cpp}"
PY="${PY:-/opt/dlami/nvme/venv/bin/python}"

mkdir -p "$OUT_DIR"/{work,logs}
LOG_FILE="$OUT_DIR/logs/quantize_qvan30b_$(date -u +%Y%m%dT%H%M%SZ).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "[$(date -u +%FT%TZ)] === QVAN-30B GGUF QUANTIZATION START: $MERGED_HF_DIR -> $OUT_DIR ==="

BF16_GGUF="$OUT_DIR/work/QVan-30B-BF16.gguf"
"$PY" "$LLAMA_DIR/convert_hf_to_gguf.py" "$MERGED_HF_DIR" \
  --outfile "$BF16_GGUF" \
  --outtype bf16

"$PY" "$LLAMA_DIR/convert_hf_to_gguf.py" "$MERGED_HF_DIR" \
  --mmproj \
  --outfile "$OUT_DIR/mmproj-QVan-30B-BF16.gguf" \
  --outtype bf16

for sidecar in qvan_audio_projector.pt qvan_prosody_bridge.pt qvan_manifest.json NOTICE; do
  if [ -f "$MERGED_HF_DIR/$sidecar" ]; then
    cp -f "$MERGED_HF_DIR/$sidecar" "$OUT_DIR/$sidecar"
  fi
done

IMATRIX_PATH="$OUT_DIR/work/qvan30b_heritage.imatrix"
"$LLAMA_DIR/build/bin/llama-imatrix" \
  -m "$BF16_GGUF" \
  -f "$CALIB_TXT" \
  -o "$IMATRIX_PATH" \
  -c 4096 \
  --chunks 600 \
  -ngl 99 \
  -t 32

for QTYPE in Q4_K_M Q5_K_M Q8_0; do
  OUT_Q="$OUT_DIR/QVan-30B-${QTYPE}.gguf"
  echo "[$(date -u +%FT%TZ)] Quantizing $QTYPE -> $OUT_Q ..."
  "$LLAMA_DIR/build/bin/llama-quantize" \
    --imatrix "$IMATRIX_PATH" \
    --token-embedding-type bf16 \
    --tensor-type "token_embd\.weight=bf16" \
    "$BF16_GGUF" \
    "$OUT_Q" \
    "$QTYPE"
  ls -lh "$OUT_Q"
done

echo "[$(date -u +%FT%TZ)] === QVAN-30B GGUF QUANTIZATION COMPLETE ==="
ls -lh "$OUT_DIR"/*.gguf
