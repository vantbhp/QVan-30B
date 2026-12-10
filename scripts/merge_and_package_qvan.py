#!/usr/bin/env python3
"""Merge QVăn-30B Stage 2 LoRA + Expanded Nôm Vocab and Package Unified `vantbhp/QVan-30B` Repo.

Supports two modes:
  1. `--merge-only`: Merges Stage 2 LoRA + expanded 260,096 Chữ Nôm embeddings into BF16 `Qwen3.8-27B`
     (ready as `--merged-llm` input for Stage 3 Prosody/TTS training).
  2. Full unified packaging (when `--prosody-bridge` is provided): Bundles merged LLM + merged
     `PhoWhisper-large` encoder + `SwiGLUAudioProjector` + `ProsodyHiddenProjector` +
     `pnnbao-ump/VieNeu-TTS-v3-Turbo` (Apache-2.0, preserving `NOTICE` attribution to Phạm Nguyễn Ngọc Bảo)
     into a single Hugging Face model directory (`CC-BY-NC-SA-4.0`, zero raw audio redistributed).
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    WhisperFeatureExtractor,
    WhisperModel,
)

from qvan.vocab_expansion import QVAN_TARGET_VOCAB_SIZE

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("qvan.merge_package")

VIENEU_PACKAGED_FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "speaker_encoder.onnx",
    "denoiser.onnx",
    "NOTICE",
    "LICENSE",
)

QVAN_UNIFIED_NOTICE = """QVăn-30B — Unified Bidirectional Speech-Vision-Nôm Cultural Heritage Model
License: CC-BY-NC-SA-4.0 (Non-Commercial Research & Educational Cultural Heritage Preservation)

Third-Party Component Attributions & Preserved Notices:
1. Core Multimodal Backbone: Qwen/Qwen3.8-27B (Apache-2.0) — Alibaba Qwen Team.
2. Vietnamese Speech Encoder: vinai/PhoWhisper-large (BSD-3-Clause) — VinAI Research.
3. 48 kHz 3-Region Vietnamese TTS Backbone: pnnbao-ump/VieNeu-TTS-v3-Turbo (Apache-2.0)
   Original architecture and weights designed and trained from scratch by Phạm Nguyễn Ngọc Bảo
   (https://github.com/pnnbao97/VieNeu-TTS). Original NOTICE and LICENSE are preserved verbatim
   under `vieneu_tts/NOTICE` and `vieneu_tts/LICENSE`.
4. 48 kHz Neural Audio Codec: OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano (Apache-2.0).

Data Governance & Compliance:
- Zero raw audio files from PhoAudiobook, GigaSpeech2-vi, VietBud500, VIVOS, or ViMD are redistributed.
- `nguyendv02/ViMD_Dataset` (CC-BY-NC-ND-4.0) is strictly Zero-Shot Evaluation-Only and excluded from all training.
"""


def merge_and_package(
    *,
    base_llm: str,
    stage1_dir: Path,
    stage2_dir: Path,
    audio_encoder_dir: str,
    output_dir: Path,
    prosody_bridge_pt: Path | None = None,
    vieneu_dir: Path | None = None,
    merge_only: bool = False,
) -> dict[str, str | int]:
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)

    s1_state = torch.load(stage1_dir / "qvan_stage1_modules.pt", map_location="cpu", weights_only=False)
    s2_state = torch.load(stage2_dir / "qvan_stage2_audio_proj.pt", map_location="cpu", weights_only=False)
    orig_len = int(s2_state.get("orig_tokenizer_len", s1_state["orig_tokenizer_len"]))

    logger.info("Loading base Qwen3.8-27B BF16 from %s...", base_llm)
    tokenizer = AutoTokenizer.from_pretrained(str(stage2_dir), trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(base_llm, trust_remote_code=True)
    processor.tokenizer = tokenizer

    llm = AutoModelForImageTextToText.from_pretrained(
        base_llm,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
    )
    llm.resize_token_embeddings(QVAN_TARGET_VOCAB_SIZE)

    # Restore expanded Chữ Nôm embeddings (Stage 2 refined rows if present, else Stage 1)
    new_in = s2_state.get("new_input_embeddings")
    if new_in is None:
        new_in = s1_state["new_input_embeddings"]
    new_out = s2_state.get("new_lm_head")
    if new_out is None:
        new_out = s1_state.get("new_lm_head")

    with torch.no_grad():
        llm.get_input_embeddings().weight[orig_len : orig_len + new_in.shape[0]].copy_(new_in.to(dtype=torch.bfloat16))
        if new_out is not None and llm.get_output_embeddings() is not None:
            llm.get_output_embeddings().weight[orig_len : orig_len + new_out.shape[0]].copy_(new_out.to(dtype=torch.bfloat16))

    lora_dir = stage2_dir / "llm_lora"
    if lora_dir.is_dir():
        logger.info("Merging Stage 2 LoRA adapter from %s...", lora_dir)
        llm = PeftModel.from_pretrained(llm, str(lora_dir)).merge_and_unload()

    llm.config.use_cache = True
    logger.info("Saving merged BF16 backbone (vocab=%d) -> %s", QVAN_TARGET_VOCAB_SIZE, output_dir)
    llm.save_pretrained(output_dir, safe_serialization=True, max_shard_size="4.8GB")
    tokenizer.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    del llm

    # Save audio_projector + qvan_config
    torch.save(
        {
            "qvan_config": s2_state["qvan_config"],
            "audio_projector": s2_state["audio_projector"],
            "orig_tokenizer_len": orig_len,
        },
        output_dir / "qvan_audio_projector.pt",
    )

    if not merge_only:
        # Merge & save PhoWhisper-large audio encoder (encoder only, ~1.2 GB BF16)
        logger.info("Packaging PhoWhisper-large encoder -> %s/audio_encoder", output_dir)
        wh = WhisperModel.from_pretrained(audio_encoder_dir, torch_dtype=torch.bfloat16)
        enc = wh.encoder
        del wh
        if (stage1_dir / "audio_encoder_lora").is_dir():
            enc = PeftModel.from_pretrained(enc, str(stage1_dir / "audio_encoder_lora")).merge_and_unload()
        enc_out = output_dir / "audio_encoder"
        enc_out.mkdir(parents=True, exist_ok=True)
        enc.save_pretrained(enc_out, safe_serialization=True)
        WhisperFeatureExtractor.from_pretrained(audio_encoder_dir).save_pretrained(enc_out)
        del enc

        if prosody_bridge_pt and prosody_bridge_pt.is_file():
            shutil.copy2(prosody_bridge_pt, output_dir / "qvan_prosody_bridge.pt")
            logger.info("Bundled Stage 3 prosody bridge -> %s/qvan_prosody_bridge.pt", output_dir)

        if vieneu_dir and vieneu_dir.is_dir():
            v_out = output_dir / "vieneu_tts"
            v_out.mkdir(parents=True, exist_ok=True)
            copied = 0
            for fname in VIENEU_PACKAGED_FILES:
                src = vieneu_dir / fname
                if src.is_file():
                    shutil.copy2(src, v_out / fname)
                    copied += 1
            logger.info("Bundled VieNeu-TTS-v3-Turbo (%d files incl. NOTICE/LICENSE) -> %s", copied, v_out)

        # Copy QVăn modeling code for reproducibility
        repo_root = Path(__file__).resolve().parent.parent
        qvan_code_out = output_dir / "qvan"
        qvan_code_out.mkdir(parents=True, exist_ok=True)
        for pyf in ("__init__.py", "modeling_qvan.py", "vocab_expansion.py", "turboquant_triton.py", "turboquant_kv_cache.py"):
            src = repo_root / "qvan" / pyf
            if src.is_file():
                shutil.copy2(src, qvan_code_out / pyf)

        (output_dir / "NOTICE").write_text(QVAN_UNIFIED_NOTICE, encoding="utf-8")

    manifest = {
        "model_name": "QVăn-30B",
        "repo_id": "vantbhp/QVan-30B",
        "license": "CC-BY-NC-SA-4.0",
        "vocab_size": QVAN_TARGET_VOCAB_SIZE,
        "orig_tokenizer_len": orig_len,
        "merge_only": bool(merge_only),
        "has_prosody_bridge": bool((output_dir / "qvan_prosody_bridge.pt").is_file()),
        "has_vieneu_tts": bool((output_dir / "vieneu_tts" / "model.safetensors").is_file()),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (output_dir / "qvan_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("DONE merge_and_package: %s", json.dumps(manifest, ensure_ascii=False))
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Merge Stage 2 & package unified QVăn-30B model directory.")
    ap.add_argument("--base-llm", default="/mnt/ramdisk/models/Qwen3.8-27B")
    ap.add_argument("--stage1-dir", default="/opt/dlami/nvme/outputs/qvan_stage1/final")
    ap.add_argument("--stage2-dir", default="/opt/dlami/nvme/outputs/qvan_stage2/final")
    ap.add_argument("--audio-encoder", default="/mnt/ramdisk/models/PhoWhisper-large")
    ap.add_argument("--prosody-bridge", default="")
    ap.add_argument("--vieneu-dir", default="/mnt/ramdisk/models/VieNeu-TTS-v3-Turbo")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--merge-only", action="store_true")
    args = ap.parse_args()

    merge_and_package(
        base_llm=args.base_llm,
        stage1_dir=Path(args.stage1_dir),
        stage2_dir=Path(args.stage2_dir),
        audio_encoder_dir=args.audio_encoder,
        output_dir=Path(args.output_dir),
        prosody_bridge_pt=Path(args.prosody_bridge) if args.prosody_bridge else None,
        vieneu_dir=Path(args.vieneu_dir) if args.vieneu_dir else None,
        merge_only=args.merge_only,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
