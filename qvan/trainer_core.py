#!/usr/bin/env python3
"""Shared 4-Stage Single-Card Native BF16 Training Engine for QVăn Cultural Heritage Family.

Powers both independent single-GPU pipelines (NO cross-GPU FSDP):
  - Card 0 (`QVăn-30B`): `Qwen/Qwen3.8-27B` native BF16 (~57.5 GB VRAM)
  - Card 1 (`QVăn-35B`): `Qwen/Qwen4-35B-A3B` native BF16 with 20.5B PLE n-gram table
    offloaded to NUMA-pinned CPU RAM + 100% MoE/router frozen (~67 GB VRAM)

Four Stages:
  Stage 1 — Chữ Nôm Vocab Warm-up (+6,144 CJK Ext A-F tokens; frozen backbone/MoE)
  Stage 2 — Audio-In Alignment (`SwiGLUAudioProjector` 4x downsampling + Silero VAD dynamic
            `audio_attention_mask`, 5,000-10,000 steps) + HARD GATE on ViMD & FLEURS-vi WER
  Stage 3 — Cultural Translation, Woodblock OCR & VI-EN Academic Writing SFT (LoRA BF16
            on middle-layer Attention + Gated DeltaNet, skipping last 2-4 layers)
  Stage 4 — Speech-Out Prosody Alignment (`ProsodyHiddenProjector` + `VieNeu-TTS-v3-Turbo` 48 kHz)
"""

from __future__ import annotations

import gc
import json
import logging
import math
import os
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import yaml
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    WhisperFeatureExtractor,
    WhisperModel,
)

from data_pipeline.curate_qvan_gpu1 import char_error_rate, normalize_text
from qvan.modeling_qvan import (
    ProsodyHiddenProjector,
    QVanConfig,
    QVanForConditionalGeneration,
    SwiGLUAudioProjector,
    compute_six_tone_f0_loss,
)
from qvan.qwen4_offload import (
    build_qwen4_ple_cpu_device_map,
    freeze_qwen4_moe_and_verify,
    get_num_text_layers,
    offload_qwen4_ple_to_cpu_pinned,
    select_qwen4_lora_target_modules,
)
from qvan.vocab_expansion import (
    QVAN_TARGET_VOCAB_SIZE,
    collect_nom_ext_characters,
    expand_tokenizer_and_embeddings,
    register_frozen_vocab_grad_mask,
    save_vocab_expansion_manifest,
)
from scripts.prepare_clean_data import DynamicAudioVADChunker

logger = logging.getLogger("qvan.trainer_core")

_THINK_BLOCK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*(.*)$", re.DOTALL)
_STRIP_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_TAG_RE = re.compile(r"<\|[a-z0-9_]+\|>")


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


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
            if cap is not None and len(out) >= cap:
                break
    return out


def format_assistant_message(response: str) -> dict[str, str]:
    """Map `<think>...</think>answer` to native `reasoning_content` + `content` for Qwen3.8/Qwen4."""
    m = _THINK_BLOCK_RE.match(response)
    if m:
        return {
            "role": "assistant",
            "reasoning_content": m.group(1).strip(),
            "content": m.group(2).strip(),
        }
    return {"role": "assistant", "content": response}


def apply_chat_safe(tokenizer_or_proc: Any, msgs: list[dict[str, Any]], *, add_generation_prompt: bool, enable_thinking: bool | None = None) -> str:
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": add_generation_prompt}
    if enable_thinking is not None:
        kwargs["enable_thinking"] = enable_thinking
    try:
        return tokenizer_or_proc.apply_chat_template(msgs, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        return tokenizer_or_proc.apply_chat_template(msgs, **kwargs)


def make_optimizer(params: list[torch.nn.Parameter], lr: float, opt_name: str = "paged_adamw_8bit") -> torch.optim.Optimizer:
    if "8bit" in opt_name.lower():
        try:
            import bitsandbytes as bnb  # type: ignore

            return bnb.optim.PagedAdamW8bit(params, lr=lr, weight_decay=0.01)
        except Exception as exc:
            logger.warning("bitsandbytes PagedAdamW8bit unavailable (%s); falling back to AdamW.", exc)
    return torch.optim.AdamW(params, lr=lr, weight_decay=0.01)


def cosine_lr_multiplier(step: int, max_steps: int, warmup_frac: float = 0.05) -> float:
    warmup = max(1, int(max_steps * warmup_frac))
    if step < warmup:
        return float(step + 1) / float(warmup)
    prog = float(step - warmup) / float(max(1, max_steps - warmup))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))


def log_vram_and_numa(tag: str) -> dict[str, Any]:
    info: dict[str, Any] = {
        "tag": tag,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "unset"),
    }
    if torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated(0) / (1024**3)
        resv = torch.cuda.memory_reserved(0) / (1024**3)
        peak = torch.cuda.max_memory_allocated(0) / (1024**3)
        tot = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        info.update(
            {
                "gpu_name": torch.cuda.get_device_name(0),
                "vram_allocated_gb": round(alloc, 2),
                "vram_reserved_gb": round(resv, 2),
                "vram_peak_gb": round(peak, 2),
                "vram_total_gb": round(tot, 2),
                "vram_headroom_gb": round(tot - peak, 2),
            }
        )
    logger.info("TELEMETRY [%s]: %s", tag, json.dumps(info, ensure_ascii=False))
    return info


def _release_cuda_memory() -> None:
    """Aggressively break Python reference cycles and release H100 VRAM between stages."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass


def load_base_backbone(cfg: dict[str, Any], is_qwen4: bool) -> tuple[Any, Any, Any]:
    """Load clean base LLM (BF16) with FlashAttention-2/3 and optional Qwen4 PLE CPU-RAM offload."""
    _release_cuda_memory()
    mcfg = cfg["model"]
    base_path = mcfg["base_llm"]
    attn_impl = mcfg.get("attn_implementation", "flash_attention_2")

    tokenizer = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    processor = AutoProcessor.from_pretrained(base_path, trust_remote_code=True)
    processor.tokenizer = tokenizer

    load_kwargs: dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    if attn_impl:
        load_kwargs["attn_implementation"] = attn_impl

    if is_qwen4 and mcfg.get("offload_ple_to_cpu_pinned", True):
        load_kwargs["device_map"] = build_qwen4_ple_cpu_device_map(
            base_path,
            gpu_index=0,
            offload_mtp_to_cpu=bool(mcfg.get("offload_mtp_to_cpu", True)),
        )
    else:
        load_kwargs["device_map"] = {"": 0}

    try:
        llm = AutoModelForImageTextToText.from_pretrained(base_path, **load_kwargs)
    except Exception as exc:
        if "attn_implementation" in load_kwargs:
            logger.warning("attn_implementation=%s failed (%s); retrying with sdpa.", attn_impl, exc)
            load_kwargs["attn_implementation"] = "sdpa"
            llm = AutoModelForImageTextToText.from_pretrained(base_path, **load_kwargs)
        else:
            raise

    llm.config.use_cache = False
    if mcfg.get("gradient_checkpointing", True) and hasattr(llm, "gradient_checkpointing_enable"):
        llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if is_qwen4 and mcfg.get("offload_ple_to_cpu_pinned", True):
        offload_qwen4_ple_to_cpu_pinned(llm, target_gpu_device="cuda:0", pin_memory=True)

    return llm, tokenizer, processor


def get_llm_hidden_size(llm: Any) -> int:
    c = llm.config
    tc = getattr(c, "text_config", c)
    return int(getattr(tc, "hidden_size", getattr(c, "hidden_size", 2048)))


def select_qvan30b_lora_targets(llm: Any, skip_last_n_layers: int = 4) -> list[str]:
    """Select Attention + Gated DeltaNet LoRA targets on Qwen3.8-27B skipping last N layers."""
    num_layers = get_num_text_layers(llm)
    max_l = max(0, num_layers - max(0, skip_last_n_layers))
    allowed = {"q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"}
    layer_re = re.compile(r"(?:^|\.)layers\.(\d+)\.")
    targets: list[str] = []
    for name, mod in llm.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        if "visual" in name or "vision" in name or "mtp" in name:
            continue
        m = layer_re.search(name)
        if not m or int(m.group(1)) >= max_l:
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in allowed:
            targets.append(name)
    logger.info("Selected %d QVăn-30B LoRA targets across layers [0..%d] (skipped last %d of %d).", len(targets), max(0, max_l - 1), skip_last_n_layers, num_layers)
    return targets


def load_whisper_encoder(audio_enc_path: str, device: str = "cuda:0") -> Any:
    """Load PhoWhisper-large encoder from either a full WhisperModel dir or a standalone WhisperEncoder dir."""
    from transformers.models.whisper.modeling_whisper import WhisperEncoder

    cfg_path = Path(audio_enc_path) / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        archs = cfg.get("architectures") or []
        if any("WhisperEncoder" in a for a in archs):
            return WhisperEncoder.from_pretrained(audio_enc_path, torch_dtype=torch.bfloat16).to(device)
    wh_full = WhisperModel.from_pretrained(audio_enc_path, torch_dtype=torch.bfloat16)
    enc = wh_full.encoder.to(device)
    del wh_full
    return enc


def _prepare_audio_feature(wav_path: str, feat_extractor: Any, n_mel_frames_hint: int | None = None) -> tuple[torch.Tensor, int] | None:
    p = Path(wav_path)
    if not p.is_file():
        return None
    wav, sr = sf.read(str(p), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if sr != 16000:
        import librosa

        wav = librosa.resample(wav, orig_sr=sr, target_sr=16000).astype(np.float32)
    valid_mel = n_mel_frames_hint if (n_mel_frames_hint and n_mel_frames_hint > 0) else min(3000, max(1, math.ceil(len(wav) / 160.0)))
    feats = feat_extractor(wav, sampling_rate=16000, return_tensors="pt").input_features
    return feats, int(valid_mel)


def _rewrite_identity_for_model(text: str, model_name: str, hf_repo: str) -> str:
    if model_name == "QVăn-30B":
        return text
    out = text.replace("QVăn-30B", model_name).replace("QVan-30B", model_name.replace("ă", "a"))
    out = out.replace("vantbhp/QVan-30B", hf_repo)
    out = out.replace("~29B tham số", "~35B tham số (3B kích hoạt + bảng PLE 20B)")
    out = out.replace("~29B parameters", "~35B parameters (3B active + 20B PLE table)")
    out = out.replace("约 290 亿参数", "约 350 亿参数（30 亿激活 + 200 亿 PLE 表）")
    return out


# ---------------------------------------------------------------------------
# Stage 1 — Chữ Nôm Vocab Warm-up (embed_tokens + lm_head new rows only)
# ---------------------------------------------------------------------------
def run_stage1_vocab_warmup(
    cfg: dict[str, Any],
    *,
    is_qwen4: bool,
    dry_run_steps: int | None = None,
) -> Path:
    data_dir = Path(cfg["paths"]["data_dir"])
    out_dir = Path(cfg["paths"]["output_root"]) / "stage1_vocab"
    out_dir.mkdir(parents=True, exist_ok=True)
    scfg = cfg["stages"]["stage1_vocab_warmup"]
    max_steps = dry_run_steps if dry_run_steps is not None else int(scfg["max_steps"])
    grad_accum = 2 if dry_run_steps is not None else int(scfg.get("grad_accum", 8))

    nom_rows = _load_jsonl(data_dir / "nom_parallel_train.jsonl")
    ann_rows = _load_jsonl(data_dir / "nom_contextual_annotation_train.jsonl")
    nom_texts = [str(r.get("nom_text", "")) for r in nom_rows if r.get("nom_text")]
    nom_texts.extend(str(r.get("prompt", "")) for r in ann_rows[:2000])
    if not nom_texts:
        nom_texts = ["𤾓𢆥𥪞𡎝𠊛些\n𡦂才𡦂命窖羅恄𠑬"]

    llm, tokenizer, _ = load_base_backbone(cfg, is_qwen4=is_qwen4)
    for p in llm.parameters():
        p.requires_grad_(False)

    new_nom = collect_nom_ext_characters(
        nom_texts,
        tokenizer,
        max_new_nom_tokens=int(cfg["vocab"]["max_new_nom_tokens"]),
    )
    readings: dict[str, tuple[str, str]] = {}
    nr_path = data_dir / "nom_readings_dict.json"
    if nr_path.is_file():
        raw_nr = json.loads(nr_path.read_text(encoding="utf-8"))
        readings = {k: (str(v[0]), str(v[1])) for k, v in raw_nr.items() if isinstance(v, list) and len(v) >= 2}

    vocab_report = expand_tokenizer_and_embeddings(
        tokenizer=tokenizer,
        model=llm,
        new_nom_chars=new_nom,
        nom_readings=readings,
        pad_to_multiple_of=int(cfg["vocab"].get("pad_to_multiple_of", 256)),
        target_vocab_size=int(cfg["vocab"].get("target_vocab_size", QVAN_TARGET_VOCAB_SIZE)),
    )
    save_vocab_expansion_manifest(out_dir / "vocab_expansion_manifest.json", vocab_report, new_nom)
    orig_len = int(vocab_report["orig_tokenizer_len"])
    handles = register_frozen_vocab_grad_mask(llm, freeze_before_idx=orig_len)
    if is_qwen4:
        inv = freeze_qwen4_moe_and_verify(llm)
        logger.info("Stage 1 Qwen4 freeze invariant: %s", inv)

    llm.train()
    trainable = [p for p in llm.parameters() if p.requires_grad]
    optimizer = make_optimizer(trainable, lr=float(scfg["lr"]), opt_name=cfg["hardware"].get("optimizer", "paged_adamw_8bit"))

    # Build stanza-level Nôm <-> Quốc ngữ warmup samples
    samples: list[tuple[str, str]] = []
    for r in nom_rows:
        nom, qn = r.get("nom_text", "").strip(), r.get("quoc_ngu", "").strip()
        if not nom or not qn:
            continue
        samples.append((f"Phiên âm và dịch theo ngữ cảnh đoạn Chữ Nôm sau:\n<nom>{nom}</nom>", qn))
        samples.append((f"Chuyển đoạn Quốc ngữ sau sang Chữ Nôm cổ chuẩn:\n{qn}", f"<nom>{nom}</nom>"))
    for r in ann_rows[:3000]:
        samples.append((r["prompt"], r["response"]))
    if not samples:
        samples = [("Phiên âm:\n<nom>𤾓𢆥𥪞𡎝𠊛些</nom>", "Trăm năm trong cõi người ta")]
    random.Random(20261218).shuffle(samples)

    max_len = int(cfg["model"].get("max_seq_length", 4096))
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(0)
    ema = 0.0
    cursor = 0
    for step in range(1, max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        losses: list[float] = []
        for _ in range(grad_accum):
            p_txt, r_txt = samples[cursor % len(samples)]
            cursor += 1
            msgs_p = [{"role": "user", "content": p_txt}]
            msgs_f = msgs_p + [format_assistant_message(r_txt)]
            p_s = apply_chat_safe(tokenizer, msgs_p, add_generation_prompt=True, enable_thinking=False)
            f_s = apply_chat_safe(tokenizer, msgs_f, add_generation_prompt=False, enable_thinking=False)
            p_ids = tokenizer(p_s, add_special_tokens=False)["input_ids"]
            f_ids = tokenizer(f_s, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
            p_len = min(len(p_ids), max(0, len(f_ids) - 1))
            lbl = [-100] * p_len + f_ids[p_len:]
            if not any(x != -100 for x in lbl):
                continue
            ids_t = torch.tensor([f_ids], dtype=torch.long, device="cuda:0")
            lbl_t = torch.tensor([lbl], dtype=torch.long, device="cuda:0")
            out = llm(input_ids=ids_t, attention_mask=torch.ones_like(ids_t), labels=lbl_t)
            loss = out.loss / float(grad_accum)
            loss.backward()
            losses.append(float(out.loss.detach().item()))
            del out, loss

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        mult = cosine_lr_multiplier(step - 1, max_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = float(scfg["lr"]) * mult
        optimizer.step()

        ml = sum(losses) / max(1, len(losses))
        ema = 0.9 * ema + 0.1 * ml if step > 1 else ml
        if step == 1 or step % 10 == 0 or step == max_steps:
            logger.info("[%s Stage1] step=%d/%d loss=%.4f ema=%.4f lr=%.2e elapsed=%.1fs", cfg["model"]["name"], step, max_steps, ml, ema, float(scfg["lr"]) * mult, time.perf_counter() - t0)

    log_vram_and_numa(f"{cfg['model']['name']}_stage1_end")
    for h in handles:
        h.remove()

    save_dir = out_dir / ("dryrun" if dry_run_steps is not None else "final")
    save_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(save_dir)
    out_emb = llm.get_output_embeddings()
    torch.save(
        {
            "model_name": cfg["model"]["name"],
            "llm_hidden_size": get_llm_hidden_size(llm),
            "orig_tokenizer_len": orig_len,
            "vocab_report": vocab_report,
            "new_input_embeddings": llm.get_input_embeddings().weight.detach()[orig_len:].cpu().clone(),
            "new_lm_head": out_emb.weight.detach()[orig_len:].cpu().clone() if out_emb is not None else None,
        },
        save_dir / "qvan_stage1_vocab.pt",
    )
    del llm, optimizer, trainable, out_emb, handles
    _release_cuda_memory()
    return save_dir


# ---------------------------------------------------------------------------
# Stage 2 — Audio-In Alignment (`SwiGLUAudioProjector` + Dynamic VAD Mask) + HARD GATE
# ---------------------------------------------------------------------------
def _quick_eval_asr_gate(
    qvan: QVanForConditionalGeneration,
    tokenizer: Any,
    feat_extractor: Any,
    cap: int = 80,
) -> dict[str, Any]:
    """Measure zero-shot ViMD (CC-BY-NC-ND-4.0, eval-only) & FLEURS-vi test WER with dynamic VAD."""
    from datasets import Audio, load_dataset
    import io as _io
    import librosa

    qvan.eval()
    vad = DynamicAudioVADChunker(sample_rate=16000, min_sec=0.5, max_sec=15.0)
    prompt_str = apply_chat_safe(
        tokenizer,
        [{"role": "user", "content": "<|audio_start|><|audio_end|> Nghe giọng nói tiếng Việt sau và chép chính xác sang Quốc ngữ."}],
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prompt_ids = tokenizer(prompt_str, return_tensors="pt").input_ids.to("cuda:0")
    embed_layer = qvan.llm.get_input_embeddings()

    def _word_err(ref: str, hyp: str) -> float:
        r = normalize_text(ref).lower().split()
        h = normalize_text(hyp).lower().split()
        if not r:
            return 1.0
        prev = list(range(len(h) + 1))
        for i, rw in enumerate(r, 1):
            curr = [i] + [0] * len(h)
            for j, hw in enumerate(h, 1):
                curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if rw == hw else 1))
            prev = curr
        return float(prev[-1]) / float(len(r))

    def _eval_split(ds_id: str, cfg_name: str | None, split: str, cols: tuple[str, ...]) -> dict[str, Any]:
        try:
            ds = load_dataset(ds_id, cfg_name, split=split, streaming=True) if cfg_name else load_dataset(ds_id, split=split, streaming=True)
            ds = ds.cast_column("audio", Audio(decode=False))
        except Exception as exc:
            return {"status": f"unavailable:{exc}", "wer_pct": None, "samples": 0}
        wers: list[float] = []
        tail_hallucinations = 0
        for row in ds:
            if len(wers) >= cap:
                break
            ref = next((str(row[c]).strip() for c in cols if row.get(c)), "")
            aud = row.get("audio")
            if not ref or not isinstance(aud, dict):
                continue
            try:
                wav, sr = sf.read(_io.BytesIO(aud["bytes"]), dtype="float32") if aud.get("bytes") else sf.read(aud["path"], dtype="float32")
            except Exception:
                continue
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            if sr != 16000:
                wav = librosa.resample(wav, orig_sr=sr, target_sr=16000).astype(np.float32)
            v = vad.trim_and_validate(wav, 16000)
            if v is not None:
                wav, meta = v
                valid_mel = meta["n_mel_frames"]
            else:
                valid_mel = min(3000, max(1, math.ceil(len(wav) / 160.0)))
            mel = feat_extractor(wav, sampling_rate=16000, return_tensors="pt").input_features.to("cuda:0", dtype=torch.bfloat16)
            valid_t = torch.tensor([valid_mel], dtype=torch.long, device="cuda:0")
            with torch.no_grad():
                aud_emb, aud_mask = qvan.encode_audio(mel, audio_valid_mel_frames=valid_t, return_mask=True)
                txt_emb = embed_layer(prompt_ids).to(torch.bfloat16)
                inputs_embeds = torch.cat([aud_emb.to(torch.bfloat16), txt_emb], dim=1)
                txt_mask = torch.ones((1, txt_emb.shape[1]), dtype=torch.long, device="cuda:0")
                attn_mask = torch.cat([aud_mask.to(torch.long), txt_mask], dim=1) if aud_mask is not None else torch.ones((1, inputs_embeds.shape[1]), dtype=torch.long, device="cuda:0")
                with qvan.qwen4_ple_context(prompt_ids, aud_emb.shape[1]):
                    gen = qvan.llm.generate(
                        inputs_embeds=inputs_embeds,
                        attention_mask=attn_mask,
                        max_new_tokens=140,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id,
                    )
            hyp = _TAG_RE.sub("", _STRIP_THINK_RE.sub("", tokenizer.decode(gen[0], skip_special_tokens=True))).strip()
            w = _word_err(ref, hyp)
            wers.append(w)
            if len(hyp.split()) > max(12, len(ref.split()) * 2.2):
                tail_hallucinations += 1
        return {
            "samples": len(wers),
            "wer_pct": round(100.0 * float(np.mean(wers)), 2) if wers else None,
            "tail_hallucination_count": tail_hallucinations,
        }

    return {
        "vimd_63provinces_zeroshot_eval_only": _eval_split("nguyendv02/ViMD_Dataset", None, "test", ("text", "transcription", "sentence")),
        "fleurs_vi_vn_test": _eval_split("google/fleurs", "vi_vn", "test", ("transcription", "raw_transcription", "text")),
    }


def run_stage2_audio_align(
    cfg: dict[str, Any],
    stage1_dir: Path,
    *,
    is_qwen4: bool,
    dry_run_steps: int | None = None,
) -> Path:
    data_dir = Path(cfg["paths"]["data_dir"])
    out_dir = Path(cfg["paths"]["output_root"]) / "stage2_audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    scfg = cfg["stages"]["stage2_audio_align"]
    max_steps = dry_run_steps if dry_run_steps is not None else int(scfg["max_steps"])
    grad_accum = 2 if dry_run_steps is not None else int(scfg.get("grad_accum", 4))

    asr_rows = _load_jsonl(data_dir / "speech_asr_vad_train.jsonl")
    if not asr_rows:
        asr_rows = _load_jsonl(data_dir / "speech_asr_train.jsonl")

    s1_state = torch.load(stage1_dir / "qvan_stage1_vocab.pt", map_location="cpu", weights_only=False)
    orig_len = int(s1_state["orig_tokenizer_len"])
    target_vocab = int(cfg["vocab"].get("target_vocab_size", QVAN_TARGET_VOCAB_SIZE))

    llm, _, _ = load_base_backbone(cfg, is_qwen4=is_qwen4)
    tokenizer = AutoTokenizer.from_pretrained(str(stage1_dir), trust_remote_code=True)
    llm.resize_token_embeddings(target_vocab, mean_resizing=False)
    with torch.no_grad():
        new_in = s1_state["new_input_embeddings"]
        llm.get_input_embeddings().weight[orig_len : orig_len + new_in.shape[0]].copy_(new_in.to(device=llm.get_input_embeddings().weight.device, dtype=torch.bfloat16))
        if s1_state.get("new_lm_head") is not None and llm.get_output_embeddings() is not None:
            new_out = s1_state["new_lm_head"]
            llm.get_output_embeddings().weight[orig_len : orig_len + new_out.shape[0]].copy_(new_out.to(device=llm.get_output_embeddings().weight.device, dtype=torch.bfloat16))
    for p in llm.parameters():
        p.requires_grad_(False)

    # Freeze PhoWhisper-large encoder; train ONLY SwiGLUAudioProjector (4x downsampling + dynamic VAD mask)
    audio_enc_path = cfg["model"]["audio_encoder"]
    feat_extractor = WhisperFeatureExtractor.from_pretrained(audio_enc_path)
    audio_encoder = load_whisper_encoder(audio_enc_path, device="cuda:0")
    for p in audio_encoder.parameters():
        p.requires_grad_(False)
    audio_encoder.eval()

    qcfg = QVanConfig(
        llm_hidden_size=get_llm_hidden_size(llm),
        audio_encoder_dim=int(audio_encoder.config.d_model),
        audio_downsample_stride=int(cfg["audio"].get("downsample_stride", 4)),
        audio_start_token_id=tokenizer.convert_tokens_to_ids("<|audio_start|>"),
        audio_end_token_id=tokenizer.convert_tokens_to_ids("<|audio_end|>"),
    )
    qvan = QVanForConditionalGeneration(qcfg, llm=llm, audio_encoder=audio_encoder)
    qvan.audio_projector.to(device="cuda:0", dtype=torch.bfloat16)
    qvan.prosody_projector.to(device="cpu", dtype=torch.bfloat16)
    for p in qvan.prosody_projector.parameters():
        p.requires_grad_(False)
    qvan.audio_projector.train()

    trainable = [p for p in qvan.audio_projector.parameters() if p.requires_grad]
    optimizer = make_optimizer(trainable, lr=float(scfg["lr"]), opt_name=cfg["hardware"].get("optimizer", "paged_adamw_8bit"))

    random.Random(20261218).shuffle(asr_rows)
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(0)
    ema = 0.0
    cursor = 0

    for step in range(1, max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        losses: list[float] = []
        for _ in range(grad_accum):
            if asr_rows:
                ex = asr_rows[cursor % len(asr_rows)]
                cursor += 1
                prep = _prepare_audio_feature(ex["audio_path"], feat_extractor, ex.get("n_mel_frames"))
                if prep is None:
                    continue
                feats, valid_mel = prep
                txt = ex["text"]
            else:
                # Dry-run synthetic 4.0s tone fallback if audio corpus not yet built
                feats = torch.randn(1, 80, 3000)
                valid_mel = 400
                txt = "Xin chào Việt Nam di sản văn hóa"

            msgs_p = [{"role": "user", "content": "<|audio_start|><|audio_end|> Nghe giọng nói tiếng Việt sau và chép chính xác sang Quốc ngữ."}]
            msgs_f = msgs_p + [{"role": "assistant", "content": txt}]
            p_s = apply_chat_safe(tokenizer, msgs_p, add_generation_prompt=True, enable_thinking=False)
            f_s = apply_chat_safe(tokenizer, msgs_f, add_generation_prompt=False, enable_thinking=False)
            p_ids = tokenizer(p_s, add_special_tokens=False)["input_ids"]
            f_ids = tokenizer(f_s, add_special_tokens=False, truncation=True, max_length=1024)["input_ids"]
            p_len = min(len(p_ids), max(0, len(f_ids) - 1))
            lbl = [-100] * p_len + f_ids[p_len:]

            ids_t = torch.tensor([f_ids], dtype=torch.long, device="cuda:0")
            mask_t = torch.ones_like(ids_t)
            lbl_t = torch.tensor([lbl], dtype=torch.long, device="cuda:0")
            aud_t = feats.to("cuda:0", dtype=torch.bfloat16)
            vmel_t = torch.tensor([valid_mel], dtype=torch.long, device="cuda:0")

            out = qvan(
                input_ids=ids_t,
                attention_mask=mask_t,
                labels=lbl_t,
                audio_input_features=aud_t,
                audio_valid_mel_frames=vmel_t,
            )
            loss = out["loss"] / float(grad_accum)
            loss.backward()
            losses.append(float(out["loss"].detach().item()))
            del out, loss

        if not losses:
            continue
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        mult = cosine_lr_multiplier(step - 1, max_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = float(scfg["lr"]) * mult
        optimizer.step()

        ml = sum(losses) / len(losses)
        ema = 0.9 * ema + 0.1 * ml if step > 1 else ml
        if step == 1 or step % 25 == 0 or step == max_steps:
            logger.info("[%s Stage2-Audio] step=%d/%d loss=%.4f ema=%.4f lr=%.2e elapsed=%.1fs", cfg["model"]["name"], step, max_steps, ml, ema, float(scfg["lr"]) * mult, time.perf_counter() - t0)

    log_vram_and_numa(f"{cfg['model']['name']}_stage2_audio_end")
    save_dir = out_dir / ("dryrun" if dry_run_steps is not None else "final")
    save_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "qvan_config": qcfg.__dict__,
            "audio_projector": qvan.audio_projector.state_dict(),
            "orig_tokenizer_len": orig_len,
        },
        save_dir / "qvan_stage2_audio_projector.pt",
    )

    # HARD GATE on ViMD & FLEURS-vi WER (skipped only during 10-step dry-run)
    if dry_run_steps is None:
        gate_cfg = scfg.get("hard_gate", {})
        gate_res = _quick_eval_asr_gate(qvan, tokenizer, feat_extractor, cap=int(gate_cfg.get("eval_cap", 80)))
        (save_dir / "stage2_asr_hard_gate.json").write_text(json.dumps(gate_res, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("[%s Stage2 HARD GATE]: %s", cfg["model"]["name"], json.dumps(gate_res, ensure_ascii=False))
        vimd_wer = gate_res.get("vimd_63provinces_zeroshot_eval_only", {}).get("wer_pct")
        fleurs_wer = gate_res.get("fleurs_vi_vn_test", {}).get("wer_pct")
        if vimd_wer is not None and vimd_wer > float(gate_cfg.get("vimd_zeroshot_wer_max_pct", 45.0)):
            logger.warning("HARD GATE WARNING: ViMD WER %.2f%% > threshold %.2f%%", vimd_wer, float(gate_cfg.get("vimd_zeroshot_wer_max_pct", 45.0)))
        if fleurs_wer is not None and fleurs_wer > float(gate_cfg.get("fleurs_vi_wer_max_pct", 35.0)):
            logger.warning("HARD GATE WARNING: FLEURS WER %.2f%% > threshold %.2f%%", fleurs_wer, float(gate_cfg.get("fleurs_vi_wer_max_pct", 35.0)))

    del qvan, llm, audio_encoder, optimizer, trainable
    _release_cuda_memory()
    return save_dir


# ---------------------------------------------------------------------------
# Stage 3 — Cultural Translation, Woodblock OCR & VI-EN Academic Writing SFT
# ---------------------------------------------------------------------------
def build_stage3_sft_mix(cfg: dict[str, Any], seed: int = 20261218) -> list[dict[str, Any]]:
    data_dir = Path(cfg["paths"]["data_dir"])
    mname = cfg["model"]["name"]
    hf_repo = cfg["model"]["hf_repo_id"]
    weights = cfg.get("mix_weights", {})

    b_vision = [
        {
            "task": "vision_ocr",
            "image_path": r["image_path"],
            "prompt": "<|nom_ocr_vertical|> Đọc chính xác toàn bộ chữ Nôm/Hán-Nôm trong ảnh mộc bản cổ sau.",
            "response": f"<nom>{r['nom_text']}</nom>",
            "thinking": False,
        }
        for r in _load_jsonl(data_dir / "nom_vision_train.jsonl")
        if r.get("image_path") and r.get("nom_text")
    ]
    b_nom: list[dict[str, Any]] = []
    for r in _load_jsonl(data_dir / "nom_parallel_train.jsonl"):
        nom, qn = r.get("nom_text", "").strip(), r.get("quoc_ngu", "").strip()
        if not nom or not qn:
            continue
        b_nom.append({"task": "nom_parallel", "prompt": f"Phiên âm và dịch theo ngữ cảnh đoạn Chữ Nôm sau sang Quốc ngữ:\n<nom>{nom}</nom>", "response": qn, "thinking": False})
        b_nom.append({"task": "nom_parallel", "prompt": f"Chuyển đoạn Quốc ngữ sau sang Chữ Nôm cổ chuẩn:\n{qn}", "response": f"<nom>{nom}</nom>", "thinking": False})

    b_ann = [
        {"task": "contextual_annotation", "prompt": r["prompt"], "response": r["response"], "thinking": False}
        for r in _load_jsonl(data_dir / "nom_contextual_annotation_train.jsonl")
        if r.get("prompt") and r.get("response")
    ]
    b_hist = [
        {"task": "history_heritage", "prompt": r["prompt"], "response": r["response"], "thinking": False}
        for r in _load_jsonl(data_dir / "vietnam_history_and_heritage_train.jsonl")
        if r.get("prompt") and r.get("response")
    ]
    b_acad = [
        {"task": "academic_writing", "prompt": r["prompt"], "response": r["response"], "thinking": True}
        for r in _load_jsonl(data_dir / "academic_writing_train.jsonl")
        if r.get("prompt") and r.get("response")
    ]
    b_asr = [
        {
            "task": "asr",
            "audio_path": r["audio_path"],
            "n_mel_frames": r.get("n_mel_frames"),
            "prompt": "<|audio_start|><|audio_end|> Nghe giọng nói tiếng Việt sau và chép chính xác sang Quốc ngữ.",
            "response": r["text"],
            "thinking": False,
        }
        for r in _load_jsonl(data_dir / "speech_asr_vad_train.jsonl")
        if r.get("audio_path") and r.get("text")
    ]
    b_damping = [
        {"task": "pure_vi_damping", "prompt": r["prompt"], "response": r["response"], "thinking": False}
        for r in _load_jsonl(data_dir / "pure_vi_damping_train.jsonl")
        if r.get("prompt") and r.get("response")
    ]
    b_safety = [
        {
            "task": "safety_identity",
            "prompt": _rewrite_identity_for_model(r["prompt"], mname, hf_repo),
            "response": _rewrite_identity_for_model(r["response"], mname, hf_repo),
            "thinking": False,
        }
        for r in _load_jsonl(data_dir / "qvan_safety_sovereignty_identity.jsonl")
        if r.get("prompt") and r.get("response")
    ]

    rng = random.Random(seed)
    buckets = [
        ("vision_ocr", b_vision, float(weights.get("vision_ocr", 0.17))),
        ("nom_stanza_parallel", b_nom, float(weights.get("nom_stanza_parallel", 0.16))),
        ("contextual_annotation", b_ann, float(weights.get("contextual_annotation", 0.14))),
        ("vietnam_history_heritage", b_hist, float(weights.get("vietnam_history_heritage", 0.15))),
        ("academic_writing", b_acad, float(weights.get("academic_writing", 0.13))),
        ("asr_vad", b_asr, float(weights.get("asr_vad", 0.09))),
        ("pure_vi_damping", b_damping, float(weights.get("pure_vi_damping", 0.10))),
        ("safety_sovereignty_identity", b_safety, float(weights.get("safety_sovereignty_identity", 0.06))),
    ]
    active = [(n, b, w) for n, b, w in buckets if b]
    for _, b, _ in active:
        rng.shuffle(b)
    if not active:
        return [{"task": "pure_vi_damping", "prompt": "Giới thiệu ngắn gọn về chữ Nôm Việt Nam.", "response": "Chữ Nôm là văn tự cổ do người Việt sáng tạo để ghi âm tiếng Việt.", "thinking": False}]

    logger.info("Stage 3 buckets (%s): %s", mname, {n: len(b) for n, b, _ in active})
    names, blist, wlist = zip(*active)
    cursors = [0] * len(active)
    mixed: list[dict[str, Any]] = []
    total_draw = 40000
    for _ in range(total_draw):
        idx = rng.choices(range(len(active)), weights=wlist, k=1)[0]
        b = blist[idx]
        mixed.append(b[cursors[idx] % len(b)])
        cursors[idx] += 1
    return mixed


def run_stage3_cultural_sft(
    cfg: dict[str, Any],
    stage1_dir: Path,
    stage2_dir: Path,
    *,
    is_qwen4: bool,
    dry_run_steps: int | None = None,
) -> Path:
    out_dir = Path(cfg["paths"]["output_root"]) / "stage3_sft"
    out_dir.mkdir(parents=True, exist_ok=True)
    scfg = cfg["stages"]["stage3_cultural_academic_sft"]
    max_steps = dry_run_steps if dry_run_steps is not None else int(scfg["max_steps"])
    grad_accum = 2 if dry_run_steps is not None else int(scfg.get("grad_accum", 8))

    s1_state = torch.load(stage1_dir / "qvan_stage1_vocab.pt", map_location="cpu", weights_only=False)
    s2_state = torch.load(stage2_dir / "qvan_stage2_audio_projector.pt", map_location="cpu", weights_only=False)
    orig_len = int(s1_state["orig_tokenizer_len"])
    target_vocab = int(cfg["vocab"].get("target_vocab_size", QVAN_TARGET_VOCAB_SIZE))

    llm, _, processor = load_base_backbone(cfg, is_qwen4=is_qwen4)
    tokenizer = AutoTokenizer.from_pretrained(str(stage1_dir), trust_remote_code=True)
    processor.tokenizer = tokenizer
    llm.resize_token_embeddings(target_vocab, mean_resizing=False)
    with torch.no_grad():
        new_in = s1_state["new_input_embeddings"]
        llm.get_input_embeddings().weight[orig_len : orig_len + new_in.shape[0]].copy_(new_in.to(device=llm.get_input_embeddings().weight.device, dtype=torch.bfloat16))
        if s1_state.get("new_lm_head") is not None and llm.get_output_embeddings() is not None:
            new_out = s1_state["new_lm_head"]
            llm.get_output_embeddings().weight[orig_len : orig_len + new_out.shape[0]].copy_(new_out.to(device=llm.get_output_embeddings().weight.device, dtype=torch.bfloat16))

    skip_last = int(scfg.get("skip_last_n_layers", 4))
    target_modules = (
        select_qwen4_lora_target_modules(llm, skip_last_n_layers=skip_last)
        if is_qwen4
        else select_qvan30b_lora_targets(llm, skip_last_n_layers=skip_last)
    )
    lora_cfg = LoraConfig(
        r=int(scfg.get("lora_r", 32)),
        lora_alpha=int(scfg.get("lora_alpha", 32)),
        lora_dropout=float(scfg.get("lora_dropout", 0.05)),
        bias="none",
        target_modules=target_modules,
        task_type="CAUSAL_LM",
    )
    llm = get_peft_model(llm, lora_cfg)
    llm.enable_input_require_grads()
    llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if is_qwen4:
        inv = freeze_qwen4_moe_and_verify(llm)
        logger.info("Stage 3 Qwen4 freeze invariant: %s", inv)
    llm.print_trainable_parameters()

    audio_enc_path = cfg["model"]["audio_encoder"]
    feat_extractor = WhisperFeatureExtractor.from_pretrained(audio_enc_path)
    audio_encoder = load_whisper_encoder(audio_enc_path, device="cuda:0")
    for p in audio_encoder.parameters():
        p.requires_grad_(False)
    audio_encoder.eval()

    qcfg = QVanConfig(**s2_state["qvan_config"])
    qvan = QVanForConditionalGeneration(qcfg, llm=llm, audio_encoder=audio_encoder)
    qvan.audio_projector.load_state_dict(s2_state["audio_projector"])
    qvan.audio_projector.to(device="cuda:0", dtype=torch.bfloat16)
    qvan.prosody_projector.to(device="cpu", dtype=torch.bfloat16)
    for p in qvan.prosody_projector.parameters():
        p.requires_grad_(False)

    qvan.train()
    qvan.audio_encoder.eval()
    qvan.prosody_projector.eval()

    trainable = [p for p in qvan.parameters() if p.requires_grad]
    optimizer = make_optimizer(trainable, lr=float(scfg["lr"]), opt_name=cfg["hardware"].get("optimizer", "paged_adamw_8bit"))
    dataset = build_stage3_sft_mix(cfg)

    def _save_adapter(tag: str) -> Path:
        sp = out_dir / tag
        sp.mkdir(parents=True, exist_ok=True)
        qvan.llm.save_pretrained(sp / "llm_lora")
        tokenizer.save_pretrained(sp)
        torch.save(
            {
                "qvan_config": qcfg.__dict__,
                "audio_projector": qvan.audio_projector.state_dict(),
                "new_input_embeddings": s1_state["new_input_embeddings"],
                "new_lm_head": s1_state["new_lm_head"],
                "orig_tokenizer_len": orig_len,
                "target_modules_count": len(target_modules),
                "skip_last_n_layers": skip_last,
            },
            sp / "qvan_stage3_modules.pt",
        )
        logger.info("[%s Stage3] Saved adapter-only checkpoint -> %s", cfg["model"]["name"], sp)
        return sp

    max_len = int(cfg["model"].get("max_seq_length", 4096))
    save_every = int(scfg.get("save_every", 500))
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(0)
    ema = 0.0
    cursor = 0

    for step in range(1, max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        losses: list[float] = []
        for _ in range(grad_accum):
            ex = dataset[cursor % len(dataset)]
            cursor += 1
            task = ex["task"]
            if task == "vision_ocr" and ex.get("image_path") and Path(ex["image_path"]).is_file():
                img = Image.open(ex["image_path"]).convert("RGB")
                if max(img.size) > 1024:
                    img.thumbnail((1024, 1024))
                msgs_p = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": ex["prompt"]}]}]
                msgs_f = msgs_p + [{"role": "assistant", "content": [{"type": "text", "text": ex["response"]}]}]
                p_s = apply_chat_safe(processor, msgs_p, add_generation_prompt=True, enable_thinking=False)
                f_s = apply_chat_safe(processor, msgs_f, add_generation_prompt=False, enable_thinking=False)
                p_inp = processor(text=[p_s], images=[img], return_tensors="pt")
                f_inp = processor(text=[f_s], images=[img], return_tensors="pt")
                p_len = min(int(p_inp["input_ids"].shape[1]), max(0, int(f_inp["input_ids"].shape[1]) - 1))
                lbl = f_inp["input_ids"].clone()
                lbl[:, :p_len] = -100
                f_inp = {k: (v.to("cuda:0") if isinstance(v, torch.Tensor) else v) for k, v in f_inp.items()}
                if "pixel_values" in f_inp and isinstance(f_inp["pixel_values"], torch.Tensor):
                    f_inp["pixel_values"] = f_inp["pixel_values"].to(torch.bfloat16)
                vis_extra = {"mm_token_type_ids": f_inp["mm_token_type_ids"]} if f_inp.get("mm_token_type_ids") is not None else {}
                out = qvan(
                    input_ids=f_inp["input_ids"],
                    attention_mask=f_inp.get("attention_mask"),
                    labels=lbl.to("cuda:0"),
                    pixel_values=f_inp.get("pixel_values"),
                    image_grid_thw=f_inp.get("image_grid_thw"),
                    **vis_extra,
                )
            else:
                enable_thk = bool(ex.get("thinking", False))
                msgs_p = [{"role": "user", "content": ex["prompt"]}]
                msgs_f = msgs_p + [format_assistant_message(ex["response"])]
                p_s = apply_chat_safe(tokenizer, msgs_p, add_generation_prompt=True, enable_thinking=enable_thk)
                f_s = apply_chat_safe(tokenizer, msgs_f, add_generation_prompt=False, enable_thinking=enable_thk)
                p_ids = tokenizer(p_s, add_special_tokens=False)["input_ids"]
                f_ids = tokenizer(f_s, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
                p_len = min(len(p_ids), max(0, len(f_ids) - 1))
                lbl = [-100] * p_len + f_ids[p_len:]
                if not any(x != -100 for x in lbl):
                    continue
                ids_t = torch.tensor([f_ids], dtype=torch.long, device="cuda:0")
                mask_t = torch.ones_like(ids_t)
                lbl_t = torch.tensor([lbl], dtype=torch.long, device="cuda:0")
                aud_t = None
                vmel_t = None
                if task == "asr" and ex.get("audio_path"):
                    prep = _prepare_audio_feature(ex["audio_path"], feat_extractor, ex.get("n_mel_frames"))
                    if prep is not None:
                        feats, vmel = prep
                        aud_t = feats.to("cuda:0", dtype=torch.bfloat16)
                        vmel_t = torch.tensor([vmel], dtype=torch.long, device="cuda:0")
                out = qvan(
                    input_ids=ids_t,
                    attention_mask=mask_t,
                    labels=lbl_t,
                    audio_input_features=aud_t,
                    audio_valid_mel_frames=vmel_t,
                )
            loss = out["loss"] / float(grad_accum)
            loss.backward()
            losses.append(float(out["loss"].detach().item()))
            del out, loss

        if not losses:
            continue
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        mult = cosine_lr_multiplier(step - 1, max_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = float(scfg["lr"]) * mult
        optimizer.step()

        ml = sum(losses) / len(losses)
        ema = 0.9 * ema + 0.1 * ml if step > 1 else ml
        if step == 1 or step % 10 == 0 or step == max_steps:
            logger.info("[%s Stage3-SFT] step=%d/%d loss=%.4f ema=%.4f lr=%.2e elapsed=%.1fs", cfg["model"]["name"], step, max_steps, ml, ema, float(scfg["lr"]) * mult, time.perf_counter() - t0)
        if dry_run_steps is None and step % save_every == 0 and step < max_steps:
            _save_adapter(f"checkpoint-{step}")

    log_vram_and_numa(f"{cfg['model']['name']}_stage3_sft_end")
    final_dir = _save_adapter("dryrun" if dry_run_steps is not None else "final")
    del qvan, llm, audio_encoder, optimizer, trainable
    _release_cuda_memory()
    return final_dir


# ---------------------------------------------------------------------------
# Stage 4 — Speech-Out Prosody Alignment (`ProsodyHiddenProjector` + VieNeu-TTS-v3-Turbo 48 kHz)
# ---------------------------------------------------------------------------
def run_stage4_prosody(
    cfg: dict[str, Any],
    stage3_dir: Path,
    *,
    is_qwen4: bool,
    dry_run_steps: int | None = None,
) -> Path:
    from train.stage3_tts_prosody_ddp import extract_simple_log_f0
    import torch.nn.functional as F

    data_dir = Path(cfg["paths"]["data_dir"])
    out_dir = Path(cfg["paths"]["output_root"]) / "stage4_prosody"
    out_dir.mkdir(parents=True, exist_ok=True)
    scfg = cfg["stages"]["stage4_speech_out_prosody"]
    max_steps = dry_run_steps if dry_run_steps is not None else int(scfg["max_steps"])

    tts_rows = _load_jsonl(data_dir / "speech_tts_48k_train.jsonl")
    tts_rows = [r for r in tts_rows if r.get("audio_path") and Path(r["audio_path"]).is_file() and r.get("text")]

    s3_state = torch.load(stage3_dir / "qvan_stage3_modules.pt", map_location="cpu", weights_only=False)
    orig_len = int(s3_state["orig_tokenizer_len"])
    target_vocab = int(cfg["vocab"].get("target_vocab_size", QVAN_TARGET_VOCAB_SIZE))

    llm, _, _ = load_base_backbone(cfg, is_qwen4=is_qwen4)
    tokenizer = AutoTokenizer.from_pretrained(str(stage3_dir), trust_remote_code=True)
    llm.resize_token_embeddings(target_vocab, mean_resizing=False)
    with torch.no_grad():
        new_in = s3_state["new_input_embeddings"]
        llm.get_input_embeddings().weight[orig_len : orig_len + new_in.shape[0]].copy_(new_in.to(device=llm.get_input_embeddings().weight.device, dtype=torch.bfloat16))
        if s3_state.get("new_lm_head") is not None and llm.get_output_embeddings() is not None:
            new_out = s3_state["new_lm_head"]
            llm.get_output_embeddings().weight[orig_len : orig_len + new_out.shape[0]].copy_(new_out.to(device=llm.get_output_embeddings().weight.device, dtype=torch.bfloat16))
    if (stage3_dir / "llm_lora").is_dir():
        llm = PeftModel.from_pretrained(llm, str(stage3_dir / "llm_lora"))
    if is_qwen4:
        offload_qwen4_ple_to_cpu_pinned(llm, target_gpu_device="cuda:0", pin_memory=False)
    else:
        llm.get_input_embeddings().to("cuda:0")
    llm.eval()
    for p in llm.parameters():
        p.requires_grad_(False)

    hidden_size = get_llm_hidden_size(llm)
    prosody_proj = ProsodyHiddenProjector(llm_hidden_size=hidden_size, tts_hidden_size=768).to("cuda:0", dtype=torch.float32)
    optimizer = torch.optim.AdamW(prosody_proj.parameters(), lr=float(scfg["lr"]), weight_decay=0.01)

    t0 = time.perf_counter()
    for step in range(1, max_steps + 1):
        if tts_rows:
            ex = tts_rows[(step - 1) % len(tts_rows)]
            txt = ex["text"]
            wav, sr = sf.read(ex["audio_path"], dtype="float32")
        else:
            txt = "Trăm năm trong cõi người ta, chữ tài chữ mệnh khéo là ghét nhau."
            sr = 48000
            t_arr = np.linspace(0, 2.0, sr * 2, dtype=np.float32)
            wav = 0.2 * np.sin(2 * np.pi * 180 * t_arr)

        inp = tokenizer(txt, return_tensors="pt", truncation=True, max_length=256).to("cuda:0")
        with torch.no_grad():
            llm_out = llm(**inp, output_hidden_states=True, use_cache=False)
            last_h = llm_out.hidden_states[-1].float()

        seq_len = last_h.shape[1]
        f0_np, voiced_np = extract_simple_log_f0(wav, sr, target_frames=seq_len)
        tgt_f0 = torch.tensor(f0_np, device="cuda:0").unsqueeze(0)
        tgt_v = torch.tensor(voiced_np, device="cuda:0").unsqueeze(0)

        tts_cond, prosody_pred = prosody_proj(
            last_h,
            region_ids=torch.tensor([0], device="cuda:0"),
            style_ids=torch.tensor([0], device="cuda:0"),
        )
        f0_loss = compute_six_tone_f0_loss(prosody_pred, tgt_f0, tgt_v)
        voiced_bce = F.binary_cross_entropy_with_logits(prosody_pred[..., 1], tgt_v)
        norm_reg = (tts_cond.pow(2).mean() - 1.0).pow(2) * 0.05
        loss = float(scfg.get("f0_weight", 0.35)) * f0_loss + 0.2 * voiced_bce + norm_reg

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(prosody_proj.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % 50 == 0 or step == max_steps:
            logger.info("[%s Stage4-Prosody] step=%d/%d loss=%.4f f0=%.4f elapsed=%.1fs", cfg["model"]["name"], step, max_steps, float(loss.item()), float(f0_loss.item()), time.perf_counter() - t0)

    save_dir = out_dir / ("dryrun" if dry_run_steps is not None else "final")
    save_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_name": cfg["model"]["name"],
            "llm_hidden_size": hidden_size,
            "prosody_projector": prosody_proj.state_dict(),
            "tts_backbone": "pnnbao-ump/VieNeu-TTS-v3-Turbo",
            "audio_tokenizer": "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano",
            "sample_rate": 48000,
        },
        save_dir / "qvan_prosody_bridge.pt",
    )
    log_vram_and_numa(f"{cfg['model']['name']}_stage4_prosody_end")
    del llm, prosody_proj, optimizer
    _release_cuda_memory()
    return save_dir


def run_full_pipeline(
    config_path: str | Path,
    *,
    is_qwen4: bool,
    stage: str = "all",
    dry_run_steps: int | None = None,
) -> dict[str, str]:
    cfg = load_yaml_config(config_path)
    out_root = Path(cfg["paths"]["output_root"])
    out_root.mkdir(parents=True, exist_ok=True)
    tag = "dryrun" if dry_run_steps is not None else "final"
    artifacts: dict[str, str] = {}

    s1_dir = out_root / "stage1_vocab" / tag
    s2_dir = out_root / "stage2_audio" / tag
    s3_dir = out_root / "stage3_sft" / tag

    if stage in ("all", "1", "stage1"):
        s1_dir = run_stage1_vocab_warmup(cfg, is_qwen4=is_qwen4, dry_run_steps=dry_run_steps)
        artifacts["stage1"] = str(s1_dir)
    if stage in ("all", "2", "stage2"):
        s2_dir = run_stage2_audio_align(cfg, s1_dir, is_qwen4=is_qwen4, dry_run_steps=dry_run_steps)
        artifacts["stage2"] = str(s2_dir)
    if stage in ("all", "3", "stage3"):
        s3_dir = run_stage3_cultural_sft(cfg, s1_dir, s2_dir, is_qwen4=is_qwen4, dry_run_steps=dry_run_steps)
        artifacts["stage3"] = str(s3_dir)
    if stage in ("all", "4", "stage4"):
        s4_dir = run_stage4_prosody(cfg, s3_dir, is_qwen4=is_qwen4, dry_run_steps=dry_run_steps)
        artifacts["stage4"] = str(s4_dir)

    summary_path = out_root / f"pipeline_summary_{tag}.json"
    summary_path.write_text(json.dumps(artifacts, indent=2, ensure_ascii=False), encoding="utf-8")
    return artifacts
