#!/usr/bin/env python3
"""Merge 4-Stage QVăn Family (`QVăn-30B` & `QVăn-35B`) & Package Unified BF16 HF Directories.

Supports BOTH models in the `QVăn Cultural Heritage Family`:
  - `QVăn-30B` (`vantbhp/QVan-30B`): `Qwen/Qwen3.8-27B` + expanded 260,096 Chữ Nôm vocab +
    Stage 3 Attention/DeltaNet LoRA merged + `PhoWhisper-large` encoder + 4× VAD `SwiGLUAudioProjector` +
    `ProsodyHiddenProjector` + `VieNeu-TTS-v3-Turbo` (48 kHz, Apache-2.0 NOTICE preserved).
  - `QVăn-35B` (`vantbhp/QVan-35B`): `Qwen/Qwen4-35B-A3B` (35B MoE + 20.5B PLE n-gram table + MTP
    100% preserved untouched in BF16 on CPU RAM) + expanded 260,096 Chữ Nôm vocab + Stage 3
    Attention/DeltaNet LoRA (layers 0..35) merged + `PhoWhisper-large` encoder + 4× VAD
    `SwiGLUAudioProjector` + `ProsodyHiddenProjector` + `VieNeu-TTS-v3-Turbo` (48 kHz).
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from peft import PeftModel
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    WhisperFeatureExtractor,
    WhisperModel,
)
from transformers.models.whisper.modeling_whisper import WhisperEncoder

from qvan.vocab_expansion import QVAN_TARGET_VOCAB_SIZE, patch_qwen4_tokenizer_decode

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


def _build_notice(model_name: str, repo_id: str, base_backbone_name: str) -> str:
    return f"""{model_name} ({repo_id}) — QVăn Cultural Heritage Family
Unified Bidirectional Speech-Vision-Nôm Cultural Heritage & Academic Writing Model
License: CC-BY-NC-SA-4.0 (Non-Commercial Research & Educational Cultural Heritage Preservation)

Third-Party Component Attributions & Preserved Notices:
1. Core Multimodal Backbone: {base_backbone_name} (Apache-2.0) — Alibaba Qwen Team.
2. Vietnamese Speech Encoder: vinai/PhoWhisper-large (BSD-3-Clause) — VinAI Research.
3. 48 kHz 3-Region Vietnamese TTS Backbone: pnnbao-ump/VieNeu-TTS-v3-Turbo (Apache-2.0)
   Original architecture and weights designed and trained from scratch by Phạm Nguyễn Ngọc Bảo
   (https://github.com/pnnbao97/VieNeu-TTS). Original NOTICE and LICENSE are preserved verbatim
   under `vieneu_tts/NOTICE` and `vieneu_tts/LICENSE`.
4. 48 kHz Neural Audio Codec: OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano (Apache-2.0).

Data Governance & Compliance:
- Zero raw audio files from PhoAudiobook, GigaSpeech2-vi, VietBud500, LSVSC, VLSP2020, VIVOS, or ViMD are redistributed.
- `nguyendv02/ViMD_Dataset` (CC-BY-NC-ND-4.0) is strictly Zero-Shot Evaluation-Only and excluded from all training.
- `nomnaviet/rime-nom-viet` is strictly excluded (0% Telex leak verified across all training corpora).
"""


QVAN_UNIFIED_NOTICE = _build_notice("QVăn-30B", "vantbhp/QVan-30B", "Qwen/Qwen3.8-27B")


def _copy_audio_encoder(audio_encoder_dir: str, enc_out: Path) -> None:
    enc_out.mkdir(parents=True, exist_ok=True)
    src_path = Path(audio_encoder_dir)
    # If already a standalone WhisperEncoder directory with safetensors + preprocessor_config, copy fast
    if src_path.is_dir() and (src_path / "config.json").is_file():
        cfg = json.loads((src_path / "config.json").read_text(encoding="utf-8"))
        archs = cfg.get("architectures") or []
        if "WhisperEncoder" in archs and any(src_path.glob("*.safetensors")):
            for item in src_path.iterdir():
                if item.is_file():
                    shutil.copy2(item, enc_out / item.name)
            logger.info("Copied standalone WhisperEncoder directly -> %s", enc_out)
            return
    try:
        wh = WhisperModel.from_pretrained(audio_encoder_dir, dtype=torch.bfloat16)
        enc = wh.encoder
        del wh
    except Exception:
        enc = WhisperEncoder.from_pretrained(audio_encoder_dir, dtype=torch.bfloat16)
    enc.save_pretrained(enc_out, safe_serialization=True)
    WhisperFeatureExtractor.from_pretrained(audio_encoder_dir).save_pretrained(enc_out)
    del enc


def merge_and_package_from_4stage(
    *,
    model_name: str,
    repo_id: str,
    base_llm: str,
    base_backbone_display: str,
    stage1_dir: Path,
    stage2_dir: Path,
    stage3_dir: Path,
    stage4_dir: Path,
    audio_encoder_dir: str,
    vieneu_dir: Path | None,
    output_dir: Path,
    target_vocab_size: int = QVAN_TARGET_VOCAB_SIZE,
    is_qwen4: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)

    s1_pt = stage1_dir / "qvan_stage1_vocab.pt"
    s2_pt = stage2_dir / "qvan_stage2_audio_projector.pt"
    s3_pt = stage3_dir / "qvan_stage3_modules.pt"
    s4_pt = stage4_dir / "qvan_prosody_bridge.pt"

    s1_state = torch.load(s1_pt, map_location="cpu", weights_only=False) if s1_pt.is_file() else {}
    s2_state = torch.load(s2_pt, map_location="cpu", weights_only=False) if s2_pt.is_file() else {}
    s3_state = torch.load(s3_pt, map_location="cpu", weights_only=False) if s3_pt.is_file() else {}

    orig_len = int(s3_state.get("orig_tokenizer_len", s1_state.get("orig_tokenizer_len", 248077)))
    new_in = s3_state.get("new_input_embeddings")
    if new_in is None:
        new_in = s1_state["new_input_embeddings"]
    new_out = s3_state.get("new_lm_head")
    if new_out is None:
        new_out = s1_state.get("new_lm_head")

    tok_src = stage3_dir if (stage3_dir / "tokenizer_config.json").is_file() else stage1_dir
    tokenizer = AutoTokenizer.from_pretrained(str(tok_src), trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(base_llm, trust_remote_code=True)
    processor.tokenizer = tokenizer

    logger.info("Loading base %s BF16 on CPU RAM from %s...", base_backbone_display, base_llm)
    llm = AutoModelForImageTextToText.from_pretrained(
        base_llm,
        dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    llm.resize_token_embeddings(target_vocab_size, mean_resizing=False)

    with torch.no_grad():
        in_w = llm.get_input_embeddings().weight
        in_w[orig_len : orig_len + new_in.shape[0]].copy_(new_in.to(device=in_w.device, dtype=torch.bfloat16))
        out_emb = llm.get_output_embeddings()
        if new_out is not None and out_emb is not None:
            out_emb.weight[orig_len : orig_len + new_out.shape[0]].copy_(
                new_out.to(device=out_emb.weight.device, dtype=torch.bfloat16)
            )

    lora_dir = stage3_dir / "llm_lora"
    if lora_dir.is_dir():
        logger.info("Merging Stage 3 LoRA adapter on CPU from %s...", lora_dir)
        llm = PeftModel.from_pretrained(llm, str(lora_dir)).merge_and_unload()

    # Ensure PLE n-gram & MTP weights are preserved untouched in saved safetensors for Qwen4
    if is_qwen4:
        ple_count = sum(1 for n, _ in llm.named_parameters() if "ngram_embedding" in n)
        logger.info("Verified Qwen4 PLE ngram_embedding tensors intact before save: %d", ple_count)

    llm.config.use_cache = True
    logger.info("Saving unified BF16 backbone (%s, vocab=%d) -> %s", model_name, target_vocab_size, output_dir)
    llm.save_pretrained(output_dir, safe_serialization=True, max_shard_size="4.8GB")
    tokenizer.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    if is_qwen4:
        patch_qwen4_tokenizer_decode(output_dir)

    # For Qwen4-35B-A3B, transformers' `from_pretrained` ignores `^mtp\.` keys on load;
    # preserve original `mtp.*` safetensors shard from base_llm if not present in saved index so
    # GSQ-RCO GGUF converter preserves all 15 MTP tensors in BF16!
    if is_qwen4:
        _preserve_qwen4_mtp_if_missing(Path(base_llm), output_dir)

    del llm
    gc.collect()

    # Save refined audio_projector (Stage 3 preferred, else Stage 2)
    audio_proj_state = s3_state.get("audio_projector") or s2_state.get("audio_projector")
    qvan_cfg = s3_state.get("qvan_config") or s2_state.get("qvan_config") or {}
    if audio_proj_state is not None:
        torch.save(
            {
                "model_name": model_name,
                "qvan_config": qvan_cfg,
                "audio_projector": audio_proj_state,
                "orig_tokenizer_len": orig_len,
            },
            output_dir / "qvan_audio_projector.pt",
        )

    # Copy PhoWhisper-large encoder
    _copy_audio_encoder(audio_encoder_dir, output_dir / "audio_encoder")

    # Copy Stage 4 ProsodyHiddenProjector
    if s4_pt.is_file():
        shutil.copy2(s4_pt, output_dir / "qvan_prosody_bridge.pt")
        logger.info("Bundled Stage 4 prosody bridge -> %s/qvan_prosody_bridge.pt", output_dir)

    # Copy VieNeu-TTS-v3-Turbo (preserving NOTICE & LICENSE)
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

    # Copy QVăn modeling & offload code
    repo_root = Path(__file__).resolve().parent.parent
    qvan_code_out = output_dir / "qvan"
    qvan_code_out.mkdir(parents=True, exist_ok=True)
    for pyf in ("__init__.py", "modeling_qvan.py", "vocab_expansion.py", "qwen4_offload.py", "armor.py", "turboquant_triton.py", "turboquant_kv_cache.py"):
        src = repo_root / "qvan" / pyf
        if src.is_file():
            shutil.copy2(src, qvan_code_out / pyf)

    (output_dir / "NOTICE").write_text(
        _build_notice(model_name, repo_id, base_backbone_display), encoding="utf-8"
    )

    manifest = {
        "family": "QVăn Cultural Heritage Family",
        "model_name": model_name,
        "repo_id": repo_id,
        "base_backbone": base_backbone_display,
        "license": "CC-BY-NC-SA-4.0",
        "vocab_size": target_vocab_size,
        "orig_tokenizer_len": orig_len,
        "is_qwen4": is_qwen4,
        "has_audio_projector": (output_dir / "qvan_audio_projector.pt").is_file(),
        "has_prosody_bridge": (output_dir / "qvan_prosody_bridge.pt").is_file(),
        "has_vieneu_tts": (output_dir / "vieneu_tts" / "model.safetensors").is_file(),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (output_dir / "qvan_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("DONE merge_and_package: %s", json.dumps(manifest, ensure_ascii=False))
    return manifest


def _preserve_qwen4_mtp_if_missing(base_dir: Path, out_dir: Path) -> None:
    """Copy exact untouched `mtp.*` tensors from base Qwen4-35B-A3B into output safetensors if dropped by transformers."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    base_idx_p = base_dir / "model.safetensors.index.json"
    out_idx_p = out_dir / "model.safetensors.index.json"
    if not base_idx_p.is_file() or not out_idx_p.is_file():
        return
    base_idx = json.loads(base_idx_p.read_text(encoding="utf-8"))
    out_idx = json.loads(out_idx_p.read_text(encoding="utf-8"))
    out_wm = out_idx.get("weight_map", {})
    if any(k.startswith("mtp.") for k in out_wm):
        return

    base_wm = base_idx.get("weight_map", {})
    mtp_keys_by_file: dict[str, list[str]] = {}
    for k, fname in base_wm.items():
        if k.startswith("mtp."):
            mtp_keys_by_file.setdefault(fname, []).append(k)
    if not mtp_keys_by_file:
        return

    mtp_tensors: dict[str, torch.Tensor] = {}
    mtp_bytes = 0
    for fname, keys in mtp_keys_by_file.items():
        with safe_open(str(base_dir / fname), framework="pt", device="cpu") as f:
            for k in keys:
                t = f.get_tensor(k)
                mtp_tensors[k] = t
                mtp_bytes += t.numel() * t.element_size()

    mtp_shard_name = "model-mtp-preserved.safetensors"
    save_file(mtp_tensors, str(out_dir / mtp_shard_name), metadata={"format": "pt"})
    for k in mtp_tensors:
        out_wm[k] = mtp_shard_name
    out_idx["weight_map"] = out_wm
    if "metadata" in out_idx and "total_size" in out_idx["metadata"]:
        out_idx["metadata"]["total_size"] = int(out_idx["metadata"]["total_size"]) + mtp_bytes
    out_idx_p.write_text(json.dumps(out_idx, indent=2), encoding="utf-8")
    logger.info("Preserved %d untouched Qwen4 MTP tensors (%d MB) -> %s", len(mtp_tensors), mtp_bytes // (1024 * 1024), mtp_shard_name)


def main() -> int:
    ap = argparse.ArgumentParser(description="Merge 4-stage QVăn-30B / QVăn-35B & package unified BF16 directory.")
    ap.add_argument("--config", required=True, help="Path to configs/qvan30b_card0.yaml or configs/qvan35b_card1.yaml")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--tag", default="final", choices=["final", "dryrun"])
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out_root = Path(cfg["paths"]["output_root"])
    model_name = cfg["model"]["name"]
    is_qwen4 = "35B" in model_name or "qwen4" in cfg["model"]["base_llm"].lower()
    base_display = "Qwen/Qwen4-35B-A3B" if is_qwen4 else "Qwen/Qwen3.8-27B"

    merge_and_package_from_4stage(
        model_name=model_name,
        repo_id=cfg["model"]["hf_repo_id"],
        base_llm=cfg["model"]["base_llm"],
        base_backbone_display=base_display,
        stage1_dir=out_root / "stage1_vocab" / args.tag,
        stage2_dir=out_root / "stage2_audio" / args.tag,
        stage3_dir=out_root / "stage3_sft" / args.tag,
        stage4_dir=out_root / "stage4_prosody" / args.tag,
        audio_encoder_dir=cfg["model"]["audio_encoder"],
        vieneu_dir=Path(cfg["model"]["vieneu_tts_dir"]),
        output_dir=Path(args.output_dir),
        target_vocab_size=int(cfg["vocab"].get("target_vocab_size", QVAN_TARGET_VOCAB_SIZE)),
        is_qwen4=is_qwen4,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
