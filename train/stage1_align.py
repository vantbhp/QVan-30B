#!/usr/bin/env python3
"""QVăn-30B Stage 1 (GPU 1): Audio Projector + Chữ Nôm Ext A-F Vocabulary Warmup.

Freezes all 64 transformer layers of `Qwen/Qwen3.8-27B` and trains ONLY:
  1. `SwiGLUAudioProjector` (1280 -> 5120, ~26M params)
  2. Top-8 layers LoRA on `vinai/PhoWhisper-large` Encoder (BSD-3-Clause)
  3. Newly added Chữ Nôm Ext A-F + control rows `[orig_len : new_len]` via selective gradient mask
     (zeroing gradients on all original pretrained rows `[0 : orig_len]`).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForImageTextToText,
    AutoTokenizer,
    WhisperFeatureExtractor,
    WhisperModel,
)

from qvan.modeling_qvan import QVanConfig, QVanForConditionalGeneration
from qvan.vocab_expansion import (
    QVAN_TARGET_VOCAB_SIZE,
    collect_nom_ext_characters,
    expand_tokenizer_and_embeddings,
    register_frozen_vocab_grad_mask,
    save_vocab_expansion_manifest,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("qvan.stage1")


def load_jsonl(path: Path, cap: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if cap is not None and len(rows) >= cap:
                break
    return rows


def build_stage1_mix(data_dir: Path, seed: int = 20261210) -> tuple[list[dict[str, Any]], list[str]]:
    nom_pairs = load_jsonl(data_dir / "nom_parallel_train.jsonl")
    asr_rows = load_jsonl(data_dir / "speech_asr_train.jsonl", cap=40000)

    nom_texts = [str(r.get("nom_text", "")) for r in nom_pairs if r.get("nom_text")]
    samples: list[dict[str, Any]] = []
    for r in nom_pairs:
        nom = r["nom_text"]
        qn = r["quoc_ngu"]
        samples.append({
            "kind": "nom_to_qn",
            "prompt": f"Phiên âm và dịch câu Chữ Nôm sau sang Quốc ngữ:\n<|nom_script|>{nom}",
            "response": f"<|quoc_ngu|>{qn}",
        })
        samples.append({
            "kind": "qn_to_nom",
            "prompt": f"Chuyển câu tiếng Việt sau sang Chữ Nôm cổ chuẩn xác:\n<|quoc_ngu|>{qn}",
            "response": f"<|nom_script|>{nom}",
        })
    for r in asr_rows:
        samples.append({
            "kind": "asr",
            "audio_path": r["audio_path"],
            "prompt": "<|audio_start|><|audio_end|> Hãy nghe đoạn âm thanh tiếng Việt và chép chính xác sang chữ Quốc ngữ chuẩn dấu câu.",
            "response": r["text"],
        })
    rng = random.Random(seed)
    rng.shuffle(samples)
    return samples, nom_texts


def main() -> int:
    ap = argparse.ArgumentParser(description="QVăn-30B Stage 1 Audio + Nôm Vocab Alignment")
    ap.add_argument("--base-llm", default="/mnt/ramdisk/models/Qwen3.8-27B")
    ap.add_argument("--audio-encoder", default="/mnt/ramdisk/models/PhoWhisper-large")
    ap.add_argument("--data-dir", default="/mnt/ramdisk/qvan_data")
    ap.add_argument("--output-dir", default="/opt/dlami/nvme/qvan_checkpoints/stage1_align")
    ap.add_argument("--max-steps", type=int, default=1200)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-new-nom", type=int, default=6144)
    ap.add_argument("--save-every", type=int, default=300)
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    logger.info("Building Stage 1 corpus mix from %s ...", data_dir)
    samples, nom_texts = build_stage1_mix(data_dir)
    logger.info("Stage 1 samples: %d (nom texts scanned: %d)", len(samples), len(nom_texts))

    tokenizer = AutoTokenizer.from_pretrained(args.base_llm, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    feat_extractor = WhisperFeatureExtractor.from_pretrained(args.audio_encoder)

    new_nom_chars = collect_nom_ext_characters(nom_texts, tokenizer, max_new_nom_tokens=args.max_new_nom)
    logger.info("Collected %d missing Chữ Nôm CJK Ext A-F / rare glyphs for vocab expansion.", len(new_nom_chars))

    llm = AutoModelForImageTextToText.from_pretrained(
        args.base_llm,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True,
    )
    llm.config.use_cache = False
    if hasattr(llm, "gradient_checkpointing_enable"):
        llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Freeze ALL base LLM parameters first
    for p in llm.parameters():
        p.requires_grad_(False)

    nom_readings_map: dict[str, tuple[str, str]] = {}
    nr_path = data_dir / "nom_readings_dict.json"
    if nr_path.is_file():
        raw_nr = json.loads(nr_path.read_text(encoding="utf-8"))
        nom_readings_map = {k: (str(v[0]), str(v[1])) for k, v in raw_nr.items() if isinstance(v, list) and len(v) >= 2}
        logger.info("Loaded %d phonetic/radical readings from %s for Phonetic-Semantic Mean Init.", len(nom_readings_map), nr_path)

    vocab_report = expand_tokenizer_and_embeddings(
        tokenizer=tokenizer,
        model=llm,
        new_nom_chars=new_nom_chars,
        nom_readings=nom_readings_map,
        pad_to_multiple_of=256,
        target_vocab_size=QVAN_TARGET_VOCAB_SIZE,
    )
    save_vocab_expansion_manifest(out_dir / "vocab_expansion_manifest.json", vocab_report, new_nom_chars)
    orig_len = int(vocab_report["orig_tokenizer_len"])
    register_frozen_vocab_grad_mask(llm, freeze_before_idx=orig_len)

    # Load PhoWhisper-large ENCODER ONLY (drop decoder to save VRAM)
    whisper_full = WhisperModel.from_pretrained(args.audio_encoder, torch_dtype=torch.bfloat16)
    audio_encoder = whisper_full.encoder.to("cuda:0")
    del whisper_full
    for p in audio_encoder.parameters():
        p.requires_grad_(False)
    # Light LoRA on top 8 layers of PhoWhisper-large encoder (layers 24..31)
    top_targets = [f"layers.{i}.self_attn.{proj}" for i in range(24, 32) for proj in ("q_proj", "v_proj")]
    audio_encoder = get_peft_model(
        audio_encoder,
        LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=top_targets, bias="none"),
    )

    hidden_size = int(getattr(llm.config, "hidden_size", getattr(getattr(llm.config, "text_config", None), "hidden_size", 5120)))
    qcfg = QVanConfig(
        llm_hidden_size=hidden_size,
        audio_encoder_dim=int(audio_encoder.config.d_model),
        audio_downsample_stride=2,
        audio_start_token_id=tokenizer.convert_tokens_to_ids("<|audio_start|>"),
        audio_end_token_id=tokenizer.convert_tokens_to_ids("<|audio_end|>"),
    )
    qvan = QVanForConditionalGeneration(qcfg, llm=llm, audio_encoder=audio_encoder)
    qvan.audio_projector.to(device="cuda:0", dtype=torch.bfloat16)
    qvan.prosody_projector.to(device="cuda:0", dtype=torch.bfloat16)
    for p in qvan.prosody_projector.parameters():
        p.requires_grad_(False)

    trainable_params = [p for p in qvan.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    logger.info("Stage 1 trainable parameters (incl. masked embed matrices): %.2fM", n_trainable / 1e6)

    try:
        import bitsandbytes as bnb  # type: ignore

        optimizer = bnb.optim.PagedAdamW8bit(trainable_params, lr=args.lr, weight_decay=0.01)
        logger.info("Using bitsandbytes PagedAdamW8bit for Stage 1 (saves ~16 GiB VRAM on expanded embeddings).")
    except Exception as exc:
        logger.warning("PagedAdamW8bit unavailable (%s); falling back to torch.optim.AdamW.", exc)
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    t0 = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)

    def _save_stage1(tag: str) -> None:
        save_p = out_dir / tag
        save_p.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(save_p)
        torch.save(
            {
                "qvan_config": qcfg.__dict__,
                "audio_projector": qvan.audio_projector.state_dict(),
                "new_input_embeddings": llm.get_input_embeddings().weight.detach()[orig_len:].cpu(),
                "new_lm_head": (
                    llm.get_output_embeddings().weight.detach()[orig_len:].cpu()
                    if llm.get_output_embeddings() is not None
                    else None
                ),
                "orig_tokenizer_len": orig_len,
                "vocab_report": vocab_report,
            },
            save_p / "qvan_stage1_modules.pt",
        )
        audio_encoder.save_pretrained(save_p / "audio_encoder_lora")
        logger.info("Saved Stage 1 checkpoint -> %s", save_p)

    step = 0
    cursor = 0
    accum_loss = 0.0
    n_samples = len(samples)

    while step < args.max_steps:
        optimizer.zero_grad(set_to_none=True)
        micro_losses: list[float] = []
        for _ in range(args.grad_accum):
            ex = samples[cursor % n_samples]
            cursor += 1
            msgs_p = [{"role": "user", "content": ex["prompt"]}]
            msgs_f = msgs_p + [{"role": "assistant", "content": ex["response"]}]
            p_str = tokenizer.apply_chat_template(msgs_p, tokenize=False, add_generation_prompt=True)
            f_str = tokenizer.apply_chat_template(msgs_f, tokenize=False, add_generation_prompt=False)
            p_ids = tokenizer(p_str, add_special_tokens=False)["input_ids"]
            f_ids = tokenizer(f_str, add_special_tokens=False, truncation=True, max_length=1536)["input_ids"]
            p_len = min(len(p_ids), len(f_ids))
            labels = [-100] * p_len + f_ids[p_len:]
            if not any(x != -100 for x in labels):
                continue

            ids_t = torch.tensor([f_ids], dtype=torch.long, device="cuda:0")
            mask_t = torch.ones_like(ids_t)
            lbl_t = torch.tensor([labels], dtype=torch.long, device="cuda:0")

            audio_feat = None
            if ex["kind"] == "asr" and ex.get("audio_path") and Path(ex["audio_path"]).is_file():
                wav, sr = sf.read(ex["audio_path"], dtype="float32")
                if wav.ndim > 1:
                    wav = wav.mean(axis=-1)
                feats = feat_extractor(wav, sampling_rate=16000, return_tensors="pt").input_features
                audio_feat = feats.to(device="cuda:0", dtype=torch.bfloat16)

            out = qvan(input_ids=ids_t, attention_mask=mask_t, labels=lbl_t, audio_input_features=audio_feat)
            loss = out["loss"] / float(args.grad_accum)
            loss.backward()
            micro_losses.append(float(out["loss"].detach().item()))

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        # Cosine LR decay with 5% warmup
        warmup = max(1, int(args.max_steps * 0.05))
        if step < warmup:
            lr_mult = float(step + 1) / float(warmup)
        else:
            prog = float(step - warmup) / float(max(1, args.max_steps - warmup))
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = args.lr * lr_mult
        optimizer.step()
        step += 1
        mean_l = sum(micro_losses) / max(1, len(micro_losses))
        accum_loss = 0.9 * accum_loss + 0.1 * mean_l if step > 1 else mean_l
        if step % 5 == 0 or step == 1 or step == args.max_steps:
            logger.info(
                "stage=1 step=%d/%d loss=%.4f ema=%.4f lr=%.2e elapsed=%.1fs",
                step, args.max_steps, mean_l, accum_loss, args.lr * lr_mult, time.perf_counter() - t0,
            )
        if step % args.save_every == 0 and step < args.max_steps:
            _save_stage1(f"checkpoint-{step}")

    _save_stage1("final")
    logger.info("STAGE 1 COMPLETE in %.1fs -> %s/final", time.perf_counter() - t0, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
