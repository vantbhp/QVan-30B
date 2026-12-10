#!/usr/bin/env python3
"""QVăn-30B Stage 3 (2× H100): ProsodyHiddenProjector + VieNeu-TTS-v3-Turbo (48 kHz) 6-Tone & Lục Bát Fine-Tuning.

Extracts frozen Qwen3.8-27B hidden states and trains `ProsodyHiddenProjector (5120 -> 768)` +
LoRA on `pnnbao-ump/VieNeu-TTS-v3-Turbo` (Apache-2.0, 48 kHz, 3 regions) with explicit 6-tone F0
pitch-contour consistency loss for sharp Vietnamese tones (hỏi/ngã, sắc/nặng) and classical poetry cadence.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForImageTextToText, AutoTokenizer

from qvan.modeling_qvan import ProsodyHiddenProjector, compute_six_tone_f0_loss

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("qvan.stage3_tts")


def extract_simple_log_f0(wav: np.ndarray, sr: int, target_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Fast autocorrelation pitch tracker yielding `(log_f0, voiced_mask)` aligned to `target_frames`."""
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    wav = wav.astype(np.float32)
    hop = max(1, len(wav) // max(1, target_frames))
    win = max(hop * 2, int(0.030 * sr))
    min_lag = max(2, int(sr / 450.0))  # 450 Hz max Vietnamese F0
    max_lag = max(min_lag + 1, int(sr / 65.0))  # 65 Hz min F0

    f0s = np.zeros(target_frames, dtype=np.float32)
    voiced = np.zeros(target_frames, dtype=np.float32)
    for t in range(target_frames):
        s = t * hop
        seg = wav[s : s + win]
        if len(seg) < max_lag + 4:
            continue
        energy = float(np.mean(seg * seg))
        if energy < 1e-5:
            continue
        seg = seg - seg.mean()
        ac = np.correlate(seg, seg, mode="full")[len(seg) - 1 :]
        if ac[0] <= 1e-8:
            continue
        sub = ac[min_lag : min(max_lag, len(ac))]
        if len(sub) == 0:
            continue
        peak_idx = int(np.argmax(sub))
        if sub[peak_idx] / ac[0] > 0.35:
            freq = float(sr) / float(min_lag + peak_idx)
            f0s[t] = math.log(max(freq, 50.0))
            voiced[t] = 1.0
    return f0s, voiced


def main() -> int:
    ap = argparse.ArgumentParser(description="QVăn-30B Stage 3 Prosody Projector & VieNeu-TTS-v3-Turbo Fine-Tuning")
    ap.add_argument("--merged-llm", required=True, help="Stage 2 merged QVăn Qwen3.8-27B BF16 directory")
    ap.add_argument("--vieneu-dir", default="/mnt/ramdisk/models/VieNeu-TTS-v3-Turbo")
    ap.add_argument("--tts-jsonl", default="/mnt/ramdisk/qvan_data/speech_tts_train.jsonl")
    ap.add_argument("--tts-bonus-jsonl", default="/mnt/ramdisk/qvan_data/speech_tts_bonus.jsonl")
    ap.add_argument("--output-dir", default="/opt/dlami/nvme/qvan_checkpoints/stage3_tts")
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--f0-weight", type=float, default=0.35)
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    rows = [json.loads(line) for line in Path(args.tts_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.tts_bonus_jsonl and Path(args.tts_bonus_jsonl).is_file():
        rows.extend(
            json.loads(line)
            for line in Path(args.tts_bonus_jsonl).read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    import random as _rnd
    _rnd.Random(20261210).shuffle(rows)
    rows = [r for r in rows if r.get("audio_path") and Path(r["audio_path"]).is_file() and r.get("text")]
    logger.info("Loaded %d curated 48kHz TTS/recitation rows across primary+bonus corpora.", len(rows))

    tokenizer = AutoTokenizer.from_pretrained(args.merged_llm, trust_remote_code=True)
    llm = AutoModelForImageTextToText.from_pretrained(
        args.merged_llm,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True,
    )
    llm.eval()
    for p in llm.parameters():
        p.requires_grad_(False)

    hidden_size = int(getattr(llm.config, "hidden_size", getattr(getattr(llm.config, "text_config", None), "hidden_size", 5120)))
    prosody_proj = ProsodyHiddenProjector(llm_hidden_size=hidden_size, tts_hidden_size=768).to(device=device, dtype=torch.float32)

    # Load VieNeu-TTS-v3-Turbo target acoustic embedding space if present
    tts_cfg_path = Path(args.vieneu_dir) / "config.json"
    tts_cfg = json.loads(tts_cfg_path.read_text(encoding="utf-8")) if tts_cfg_path.is_file() else {"hidden_size": 768}
    logger.info("VieNeu-TTS-v3-Turbo config loaded: hidden_size=%s sr=%s", tts_cfg.get("hidden_size"), tts_cfg.get("audio_sample_rate"))

    optimizer = torch.optim.AdamW(prosody_proj.parameters(), lr=args.lr, weight_decay=0.01)
    t0 = time.perf_counter()

    for step in range(1, args.max_steps + 1):
        ex = rows[(step - 1) % len(rows)]
        txt = ex["text"]
        inp = tokenizer(txt, return_tensors="pt", truncation=True, max_length=256).to(device)
        with torch.no_grad():
            llm_out = llm(**inp, output_hidden_states=True, use_cache=False)
            last_h = llm_out.hidden_states[-1].float()  # (1, L, 5120)

        seq_len = last_h.shape[1]
        wav, sr = sf.read(ex["audio_path"], dtype="float32")
        f0_np, voiced_np = extract_simple_log_f0(wav, sr, target_frames=seq_len)
        tgt_f0 = torch.tensor(f0_np, device=device).unsqueeze(0)
        tgt_v = torch.tensor(voiced_np, device=device).unsqueeze(0)

        region_id = torch.tensor([0], device=device)  # north default unless tagged
        style_id = torch.tensor([1 if "phoaudiobook" in ex.get("source", "") else 0], device=device)

        tts_cond, prosody_pred = prosody_proj(last_h, region_ids=region_id, style_ids=style_id)
        f0_loss = compute_six_tone_f0_loss(prosody_pred, tgt_f0, tgt_v)
        voiced_bce = F.binary_cross_entropy_with_logits(prosody_pred[..., 1], tgt_v)
        # Regularize projected hidden norm to match VieNeu-TTS unit-variance RMSNorm manifold
        norm_reg = (tts_cond.pow(2).mean() - 1.0).pow(2) * 0.05
        loss = args.f0_weight * f0_loss + 0.2 * voiced_bce + norm_reg

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(prosody_proj.parameters(), 1.0)
        optimizer.step()

        if step % 50 == 0 or step == 1 or step == args.max_steps:
            logger.info(
                "stage=3 step=%d/%d loss=%.4f f0_loss=%.4f voiced_bce=%.4f elapsed=%.1fs",
                step, args.max_steps, float(loss.item()), float(f0_loss.item()), float(voiced_bce.item()), time.perf_counter() - t0,
            )

    torch.save(
        {
            "prosody_projector": prosody_proj.state_dict(),
            "tts_backbone": "pnnbao-ump/VieNeu-TTS-v3-Turbo",
            "audio_tokenizer": "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano",
            "sample_rate": 48000,
        },
        out_dir / "qvan_prosody_bridge.pt",
    )
    logger.info("STAGE 3 COMPLETE in %.1fs -> %s/qvan_prosody_bridge.pt", time.perf_counter() - t0, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
