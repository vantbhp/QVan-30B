#!/usr/bin/env python3
"""QVăn-30B Stage 2 (2× H100 DDP): Unified Bidirectional Multimodal SFT.

Launches via:
    torchrun --nproc_per_node=2 -m train.stage2_multimodal_sft_ddp ...

Unfreezes LoRA (r=64, alpha=128) across Qwen3.8-27B (48 Linear Attn + 16 Full Attn + Vision Merger)
+ SwiGLUAudioProjector + expanded Chữ Nôm embeddings, training jointly on 4 balanced tasks:
  - 25% Real + Synthetic Chữ Nôm Vision OCR (Han_Nom_Dataset + NomNaOCR + nom-ocr-data + NomNaTong)
  - 25% Bidirectional Chữ Nôm <-> Quốc Ngữ Translation, Transliteration & Exegesis
  - 25% 3-Region Vietnamese ASR & Audio -> Chữ Nôm (GigaSpeech2-vi, VietBud500, VLSP, LSVSC, VietMed)
  - 25% Prosody-Annotated Script Generation (preparing region/style/6-tone cadence for Stage 3 TTS)
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import re
import time
from pathlib import Path
from typing import Any

import soundfile as sf
import torch
import torch.distributed as dist
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    WhisperFeatureExtractor,
    WhisperModel,
)

from contextlib import nullcontext
from data_pipeline.build_qvan_safety_identity import build_datasets as build_safety_datasets
from qvan.modeling_qvan import QVanConfig, QVanForConditionalGeneration
from qvan.vocab_expansion import QVAN_TARGET_VOCAB_SIZE, register_frozen_vocab_grad_mask

_THINK_BLOCK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*(.*)$", re.DOTALL)


def format_assistant_msg_for_qwen38(response: str) -> dict[str, str]:
    """Map `<think>...</think>answer` to Qwen3.8 native `reasoning_content` + `content` fields.

    Prevents Qwen3.8 chat_template from prepending an empty `<think>\\n\\n</think>` block
    ahead of an inline `<think>...</think>` inside `content`.
    """
    m = _THINK_BLOCK_RE.match(response)
    if m:
        return {
            "role": "assistant",
            "reasoning_content": m.group(1).strip(),
            "content": m.group(2).strip(),
        }
    return {"role": "assistant", "content": response}

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("qvan.stage2_ddp")


def _load_jsonl(path: Path, cap: int | None = None) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
            if cap and len(out) >= cap:
                break
    return out


def build_balanced_4task_dataset(data_dir: Path, seed: int = 20261210) -> list[dict[str, Any]]:
    vision_real = _load_jsonl(data_dir / "nom_vision_train.jsonl") + _load_jsonl(data_dir / "nom_vision_bonus.jsonl")
    vision_synth = _load_jsonl(data_dir / "nom_synth_train.jsonl")
    nom_parallel = _load_jsonl(data_dir / "nom_parallel_train.jsonl")
    nom_distill_rows = _load_jsonl(data_dir / "nom_distill_think_train.jsonl")
    self_replay_rows = _load_jsonl(data_dir / "qvan_self_replay_train.jsonl") + _load_jsonl(
        data_dir / "qvan_self_replay_qwen4_train.jsonl"
    )
    asr_rows = _load_jsonl(data_dir / "speech_asr_train.jsonl") + _load_jsonl(data_dir / "speech_asr_bonus.jsonl")
    tts_rows = _load_jsonl(data_dir / "speech_tts_train.jsonl") + _load_jsonl(data_dir / "speech_tts_bonus.jsonl")
    safety_path = data_dir / "qvan_safety_sovereignty_identity.jsonl"
    if not safety_path.is_file():
        build_safety_datasets(data_dir)
    safety_rows = _load_jsonl(safety_path)

    b_vision: list[dict[str, Any]] = []
    for r in vision_real:
        if r.get("image_path") and r.get("nom_text"):
            b_vision.append({
                "task": "vision_ocr",
                "image_path": r["image_path"],
                "prompt": "<|nom_ocr_vertical|> Đọc chính xác toàn bộ chữ Nôm/Hán-Nôm trong ảnh tư liệu cổ sau.",
                "response": f"<|nom_script|>{r['nom_text']}",
            })
    for r in vision_synth:
        if r.get("image_path") and r.get("response"):
            b_vision.append({
                "task": "vision_ocr",
                "image_path": r["image_path"],
                "prompt": r["prompt"],
                "response": r["response"],
            })

    b_nom: list[dict[str, Any]] = []
    for r in nom_parallel:
        nom, qn = r.get("nom_text", "").strip(), r.get("quoc_ngu", "").strip()
        if not nom or not qn:
            continue
        b_nom.append({
            "task": "nom_text",
            "prompt": f"Phiên âm và dịch sang tiếng Việt hiện đại:\n<|nom_script|>{nom}",
            "response": f"<|quoc_ngu|>{qn}",
        })
        b_nom.append({
            "task": "nom_text",
            "prompt": f"Chuyển câu sau sang Chữ Nôm chuẩn cổ học:\n<|quoc_ngu|>{qn}",
            "response": f"<|nom_script|>{nom}",
        })

    b_nom_think: list[dict[str, Any]] = [
        {
            "task": "nom_distill_think",
            "prompt": r["prompt"],
            "response": r["response"],
        }
        for r in nom_distill_rows
        if r.get("prompt") and r.get("response")
    ]

    b_self_replay: list[dict[str, Any]] = [
        {
            "task": "self_replay",
            "prompt": r["prompt"],
            "response": r["response"],
        }
        for r in self_replay_rows
        if r.get("prompt") and r.get("response")
    ]

    b_asr: list[dict[str, Any]] = [
        {
            "task": "asr",
            "audio_path": r["audio_path"],
            "prompt": "<|audio_start|><|audio_end|> Nghe giọng nói tiếng Việt sau và chép chính xác sang Quốc ngữ.",
            "response": r["text"],
        }
        for r in asr_rows
        if r.get("audio_path") and r.get("text")
    ]

    b_tts_script: list[dict[str, Any]] = [
        {
            "task": "prosody_script",
            "prompt": f"Chuẩn bị kịch bản đọc diễn cảm 6 thanh điệu chuẩn tiếng Việt cho câu sau:\n{r['text']}",
            "response": f"<|speech_start|><|tone_strict|>{r['text']}<|speech_end|>",
        }
        for r in tts_rows
        if r.get("text")
    ]

    b_safety: list[dict[str, Any]] = [
        {
            "task": "safety_sovereignty",
            "prompt": r["prompt"],
            "response": r["response"],
        }
        for r in safety_rows
        if r.get("prompt") and r.get("response")
    ]

    rng = random.Random(seed)
    all_buckets = (b_vision, b_nom, b_nom_think, b_self_replay, b_asr, b_tts_script, b_safety)
    for b in all_buckets:
        rng.shuffle(b)

    logger.info(
        "Stage 2 buckets: vision=%d nom_direct=%d nom_think=%d self_replay=%d asr=%d tts_script=%d safety=%d",
        len(b_vision),
        len(b_nom),
        len(b_nom_think),
        len(b_self_replay),
        len(b_asr),
        len(b_tts_script),
        len(b_safety),
    )

    # Interleave paired items per bucket so 2-GPU DDP ranks process the SAME modality simultaneously.
    # 16-pair cycle (32 samples/cycle):
    #   3x vision (18.75%), 2x nom_direct (12.50%), 2x nom_distill_think (12.50%, fallback to nom_direct),
    #   3x asr (18.75%), 1x tts_script (6.25%), 3x self_replay (18.75%), 2x safety_sovereignty (12.50%).
    think_slot = b_nom_think if b_nom_think else b_nom
    core_schedule = [
        b_vision, b_nom, b_asr, b_self_replay,
        b_vision, think_slot, b_asr, b_safety,
        b_vision, b_nom, b_tts_script, b_self_replay,
        think_slot, b_asr, b_self_replay, b_safety,
    ]
    core_schedule = [b for b in core_schedule if b]
    cursors = {id(b): 0 for b in all_buckets}
    max_bucket_len = max((len(b) for b in core_schedule), default=0)
    total_cycles = max(max_bucket_len // 4, 25000) if max_bucket_len > 0 else 0
    mixed: list[dict[str, Any]] = []
    for _ in range(total_cycles):
        for b in core_schedule:
            idx = cursors[id(b)]
            mixed.append(b[idx % len(b)])
            mixed.append(b[(idx + 1) % len(b)])
            cursors[id(b)] = idx + 2
    return mixed


def main() -> int:
    ap = argparse.ArgumentParser(description="QVăn-30B Stage 2 Unified 2xH100 DDP Multimodal SFT")
    ap.add_argument("--base-llm", default="/mnt/ramdisk/models/Qwen3.8-27B")
    ap.add_argument("--audio-encoder", default="/mnt/ramdisk/models/PhoWhisper-large")
    ap.add_argument("--stage1-dir", default="/opt/dlami/nvme/qvan_checkpoints/stage1_align/final")
    ap.add_argument("--data-dir", default="/mnt/ramdisk/qvan_data")
    ap.add_argument("--output-dir", default="/opt/dlami/nvme/qvan_checkpoints/stage2_sft")
    ap.add_argument("--max-steps", type=int, default=4000)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--save-every", type=int, default=500)
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    is_main = local_rank == 0

    stage1_dir = Path(args.stage1_dir)
    out_dir = Path(args.output_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(str(stage1_dir), trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(args.base_llm, trust_remote_code=True)
    processor.tokenizer = tokenizer
    feat_extractor = WhisperFeatureExtractor.from_pretrained(args.audio_encoder)

    s1_state = torch.load(stage1_dir / "qvan_stage1_modules.pt", map_location="cpu", weights_only=False)
    orig_len = int(s1_state["orig_tokenizer_len"])

    llm = AutoModelForImageTextToText.from_pretrained(
        args.base_llm,
        torch_dtype=torch.bfloat16,
        device_map={"": local_rank},
        trust_remote_code=True,
    )
    llm.resize_token_embeddings(QVAN_TARGET_VOCAB_SIZE)
    with torch.no_grad():
        new_in = s1_state["new_input_embeddings"]
        llm.get_input_embeddings().weight[orig_len : orig_len + new_in.shape[0]].copy_(new_in.to(device=device, dtype=torch.bfloat16))
        if s1_state.get("new_lm_head") is not None and llm.get_output_embeddings() is not None:
            new_out = s1_state["new_lm_head"]
            llm.get_output_embeddings().weight[orig_len : orig_len + new_out.shape[0]].copy_(new_out.to(device=device, dtype=torch.bfloat16))

    llm.config.use_cache = False
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "in_proj_qkv", "out_proj"],
        task_type="CAUSAL_LM",
    )
    llm = get_peft_model(llm, lora_cfg)
    llm.enable_input_require_grads()
    llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # Keep Stage-1 aligned expanded Chữ Nôm embeddings & lm_head frozen during Stage 2 DDP:
    # Stage 1 already aligned all 6,144 new Nôm rows (1,200 steps, loss=1.3639). Keeping them frozen
    # avoids 16 GB/GPU of DDP grad/bucket/optimizer overhead on 260K×5120×2 while LoRA r=64 adapts all 64 layers.
    if is_main:
        llm.print_trainable_parameters()

    whisper_full = WhisperModel.from_pretrained(args.audio_encoder, torch_dtype=torch.bfloat16)
    audio_encoder = whisper_full.encoder.to(device)
    del whisper_full
    if (stage1_dir / "audio_encoder_lora").is_dir():
        audio_encoder = PeftModel.from_pretrained(audio_encoder, str(stage1_dir / "audio_encoder_lora")).merge_and_unload()
    for p in audio_encoder.parameters():
        p.requires_grad_(False)

    qcfg = QVanConfig(**s1_state["qvan_config"])
    qvan = QVanForConditionalGeneration(qcfg, llm=llm, audio_encoder=audio_encoder)
    qvan.audio_projector.load_state_dict(s1_state["audio_projector"])
    qvan.audio_projector.to(device=device, dtype=torch.bfloat16)
    qvan.prosody_projector.to(device=device, dtype=torch.bfloat16)
    for p in qvan.prosody_projector.parameters():
        p.requires_grad_(False)
    # CRITICAL: AutoModel.from_pretrained() defaults to eval() mode in transformers 5.x, which silently
    # disables gradient checkpointing (`if self.gradient_checkpointing and self.training:`).
    qvan.train()
    qvan.audio_encoder.eval()
    qvan.prosody_projector.eval()

    ddp_model: Any = DDP(qvan, device_ids=[local_rank], find_unused_parameters=True) if world_size > 1 else qvan
    trainable_params = [p for p in ddp_model.parameters() if p.requires_grad]

    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.PagedAdamW8bit(trainable_params, lr=args.lr, weight_decay=0.01)
    except Exception:
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    dataset = build_balanced_4task_dataset(Path(args.data_dir))
    if is_main:
        logger.info("Stage 2 balanced 4-task dataset size: %d | world_size=%d", len(dataset), world_size)

    def _save_ckpt(tag: str) -> None:
        if not is_main:
            return
        save_p = out_dir / tag
        save_p.mkdir(parents=True, exist_ok=True)
        raw = ddp_model.module if hasattr(ddp_model, "module") else ddp_model
        raw.llm.save_pretrained(save_p / "llm_lora")
        tokenizer.save_pretrained(save_p)
        raw_base = raw.llm.get_base_model() if hasattr(raw.llm, "get_base_model") else raw.llm
        new_in_emb = raw_base.get_input_embeddings().weight[orig_len:].detach().cpu().clone()
        out_emb_mod = raw_base.get_output_embeddings()
        new_out_emb = out_emb_mod.weight[orig_len:].detach().cpu().clone() if out_emb_mod is not None else None
        torch.save(
            {
                "qvan_config": qcfg.__dict__,
                "audio_projector": raw.audio_projector.state_dict(),
                "new_input_embeddings": new_in_emb,
                "new_lm_head": new_out_emb,
                "orig_tokenizer_len": orig_len,
            },
            save_p / "qvan_stage2_audio_proj.pt",
        )
        logger.info("Saved Stage 2 checkpoint -> %s", save_p)

    t0 = time.perf_counter()
    step = 0
    cursor = local_rank
    ema = 0.0
    n_ds = len(dataset)

    while step < args.max_steps:
        optimizer.zero_grad(set_to_none=True)
        losses: list[float] = []
        for micro_idx in range(args.grad_accum):
            ex = dataset[cursor % n_ds]
            cursor += world_size
            task = ex["task"]
            sync_ctx = (
                ddp_model.no_sync()
                if (world_size > 1 and micro_idx < args.grad_accum - 1)
                else nullcontext()
            )
            with sync_ctx:
                if task == "vision_ocr" and ex.get("image_path") and Path(ex["image_path"]).is_file():
                    img = Image.open(ex["image_path"]).convert("RGB")
                    if max(img.size) > 1024:
                        img.thumbnail((1024, 1024))
                    msgs_p = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": ex["prompt"]}]}]
                    msgs_f = msgs_p + [{"role": "assistant", "content": [{"type": "text", "text": ex["response"]}]}]
                    p_str = processor.apply_chat_template(msgs_p, tokenize=False, add_generation_prompt=True)
                    f_str = processor.apply_chat_template(msgs_f, tokenize=False, add_generation_prompt=False)
                    p_inp = processor(text=[p_str], images=[img], return_tensors="pt")
                    f_inp = processor(text=[f_str], images=[img], return_tensors="pt")
                    p_len = min(int(p_inp["input_ids"].shape[1]), int(f_inp["input_ids"].shape[1]))
                    lbl = f_inp["input_ids"].clone()
                    lbl[:, :p_len] = -100
                    f_inp = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in f_inp.items()}
                    if "pixel_values" in f_inp and isinstance(f_inp["pixel_values"], torch.Tensor):
                        f_inp["pixel_values"] = f_inp["pixel_values"].to(torch.bfloat16)
                    vis_extra: dict[str, Any] = {}
                    if f_inp.get("mm_token_type_ids") is not None:
                        vis_extra["mm_token_type_ids"] = f_inp["mm_token_type_ids"]
                    out = ddp_model(
                        input_ids=f_inp["input_ids"],
                        attention_mask=f_inp.get("attention_mask"),
                        labels=lbl.to(device),
                        pixel_values=f_inp.get("pixel_values"),
                        image_grid_thw=f_inp.get("image_grid_thw"),
                        **vis_extra,
                    )
                else:
                    msgs_p = [{"role": "user", "content": ex["prompt"]}]
                    msgs_f = msgs_p + [format_assistant_msg_for_qwen38(ex["response"])]
                    p_str = tokenizer.apply_chat_template(msgs_p, tokenize=False, add_generation_prompt=True)
                    f_str = tokenizer.apply_chat_template(msgs_f, tokenize=False, add_generation_prompt=False)
                    p_ids = tokenizer(p_str, add_special_tokens=False)["input_ids"]
                    f_ids = tokenizer(f_str, add_special_tokens=False, truncation=True, max_length=1536)["input_ids"]
                    p_len = min(len(p_ids), max(0, len(f_ids) - 1))
                    lbl_list = [-100] * p_len + f_ids[p_len:]
                    ids_t = torch.tensor([f_ids], dtype=torch.long, device=device)
                    mask_t = torch.ones_like(ids_t)
                    lbl_t = torch.tensor([lbl_list], dtype=torch.long, device=device)
                    audio_feat = None
                    if task == "asr" and ex.get("audio_path") and Path(ex["audio_path"]).is_file():
                        wav, _ = sf.read(ex["audio_path"], dtype="float32")
                        if wav.ndim > 1:
                            wav = wav.mean(axis=-1)
                        audio_feat = feat_extractor(wav, sampling_rate=16000, return_tensors="pt").input_features.to(device=device, dtype=torch.bfloat16)
                    out = ddp_model(input_ids=ids_t, attention_mask=mask_t, labels=lbl_t, audio_input_features=audio_feat)

                loss = out["loss"] / float(args.grad_accum)
                loss.backward()
                losses.append(float(out["loss"].detach().item()))
                del out, loss

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        warmup = max(1, int(args.max_steps * 0.04))
        if step < warmup:
            lr_mult = float(step + 1) / float(warmup)
        else:
            prog = float(step - warmup) / float(max(1, args.max_steps - warmup))
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = args.lr * lr_mult
        optimizer.step()
        step += 1
        ml = sum(losses) / max(1, len(losses))
        ema = 0.9 * ema + 0.1 * ml if step > 1 else ml
        if is_main and (step % 10 == 0 or step == 1 or step == args.max_steps):
            logger.info(
                "stage=2 step=%d/%d loss=%.4f ema=%.4f lr=%.2e elapsed=%.1fs",
                step, args.max_steps, ml, ema, args.lr * lr_mult, time.perf_counter() - t0,
            )
        if step % args.save_every == 0 and step < args.max_steps:
            _save_ckpt(f"checkpoint-{step}")

    _save_ckpt("final")
    if world_size > 1:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
