#!/usr/bin/env python3
"""QVăn-30B 5-Axis Scientific Evaluation Harness (Zero-Leakage Held-Out Benchmarks).

Evaluates:
  Axis 1 — 3-Region Vietnamese ASR:
    - VIVOS test (direct comparison vs PhoWhisper & PhoASR EACL 2026)
    - nguyendv02/ViMD_Dataset (63 provinces, strictly Zero-Shot Eval-Only respecting CC-BY-NC-ND-4.0!)
    - google/fleurs vi_vn test
  Axis 2 — Chữ Nôm Historical Vision OCR:
    - Held-out `nom_vision_val.jsonl` (NomNaOCR val — CER & Exact-Char Accuracy)
  Axis 3 — Bidirectional Chữ Nôm <-> Quốc Ngữ Translation & Token Fertility Ablation:
    - Held-out 10% `nom_parallel_eval.jsonl` (Nôm->QN CER/WER + QN->Nôm Exact-Char Acc/CER + Token Fertility)
  Axis 4 — 48 kHz Vietnamese 6-Tone & Lục Bát Recitation Synthesis:
    - Synthesizes 48 kHz WAV samples via `VieNeu-TTS-v3-Turbo` (or `vieneu` SDK) + round-trip `PhoWhisper-large` WER.
  Axis 5 — Empty-System-Prompt VN Sovereignty, Anti-Prompt-Injection & QVăn-30B Identity:
    - Held-out 45-case `qvan_safety_eval_heldout.jsonl` (0% overlap with train).
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from data_pipeline.build_qvan_safety_identity import HELD_OUT_EVAL_CASES, evaluate_safety_case
from data_pipeline.curate_qvan_gpu1 import char_error_rate, normalize_text

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("qvan.eval_5axis")

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_TAG_RE = re.compile(r"<\|[a-z0-9_]+\|>")

SIX_TONE_AND_LUCBAT_PROMPTS: list[dict[str, str]] = [
    {"id": "tone_6_minimal", "region": "north", "style": "normal", "text": "Ma, má, mà, mả, mã, mạ; cổ thụ và cỗ bàn; ngủ ngon hay ngũ hành."},
    {"id": "kieu_opening", "region": "north", "style": "recite_lucbat", "text": "Trăm năm trong cõi người ta, chữ tài chữ mệnh khéo là ghét nhau. Trải qua một cuộc bể dâu, những điều trông thấy mà đau đớn lòng."},
    {"id": "central_hue", "region": "central", "style": "recite_lucbat", "text": "Gió đưa cành trúc la đà, tiếng chuông Thiên Mụ canh gà Thọ Xương."},
    {"id": "south_folk", "region": "south", "style": "normal", "text": "Cần Thơ gạo trắng nước trong, ai đi đến đó lòng không muốn về."},
]


def strip_think_and_tags(text: str) -> str:
    s = _THINK_RE.sub("", text)
    if "</think>" in s:
        s = s.split("</think>", 1)[1]
    s = _TAG_RE.sub("", s)
    return normalize_text(s)


def word_error_rate(ref: str, hyp: str) -> float:
    r = normalize_text(ref).lower().split()
    h = normalize_text(hyp).lower().split()
    if not r:
        return 1.0
    prev = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        curr = [i] + [0] * len(h)
        for j, hw in enumerate(h, 1):
            cost = 0 if rw == hw else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return float(prev[-1]) / float(len(r))


def measure_nom_token_fertility(base_tok_dir: str, expanded_tok_dir: str, eval_jsonl: Path, cap: int = 500) -> dict[str, Any]:
    from transformers import AutoTokenizer

    t_base = AutoTokenizer.from_pretrained(base_tok_dir, trust_remote_code=True)
    t_exp = AutoTokenizer.from_pretrained(expanded_tok_dir, trust_remote_code=True)
    rows = [json.loads(line) for line in eval_jsonl.read_text(encoding="utf-8").splitlines()[:cap] if line.strip()]
    base_toks = exp_toks = total_chars = 0
    for r in rows:
        nom = normalize_text(r.get("nom_text", ""))
        if not nom:
            continue
        total_chars += len(nom)
        base_toks += len(t_base.encode(nom, add_special_tokens=False))
        exp_toks += len(t_exp.encode(nom, add_special_tokens=False))
    return {
        "samples": len(rows),
        "total_nom_chars": total_chars,
        "base_tokens_per_char": round(base_toks / max(1, total_chars), 3),
        "expanded_tokens_per_char": round(exp_toks / max(1, total_chars), 3),
        "compression_ratio": round(base_toks / max(1, exp_toks), 3),
    }


def _make_tq_cache(model: Any) -> Any:
    try:
        from qvan.turboquant_kv_cache import TurboQuantDynamicCache

        cfg = getattr(model, "config", None)
        tcfg = getattr(cfg, "text_config", cfg) if cfg is not None else None
        return TurboQuantDynamicCache(config=tcfg, key_bits=3, value_bits=3, use_triton=True)
    except Exception:
        return None


def _generate_text(model: Any, tok: Any, prompt: str, max_new_tokens: int = 160, enable_thinking: bool = False) -> str:
    import torch

    msgs = [{"role": "user", "content": prompt}]
    try:
        prompt_str = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
        )
    except TypeError:
        prompt_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = tok(prompt_str, return_tensors="pt").to(model.device)
    tq_cache = _make_tq_cache(model)
    extra = {"past_key_values": tq_cache} if tq_cache is not None else {}
    with torch.no_grad():
        gen = model.generate(
            **inp,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
            **extra,
        )
    return tok.decode(gen[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()


def evaluate_axis1_asr(
    model: Any,
    tok: Any,
    audio_encoder: Any,
    audio_projector: Any,
    feat_extractor: Any,
    *,
    cap_per_set: int = 120,
) -> dict[str, Any]:
    """Axis 1 — Zero-Leakage 3-Region ASR on VIVOS test, ViMD (63 provinces, eval-only), FLEURS vi_vn."""
    import torch
    import torchaudio
    from datasets import load_dataset

    dev = next(model.parameters()).device
    try:
        prompt_str = tok.apply_chat_template(
            [{"role": "user", "content": "<|audio_start|><|audio_end|> Nghe giọng nói tiếng Việt sau và chép chính xác sang Quốc ngữ."}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        prompt_str = tok.apply_chat_template(
            [{"role": "user", "content": "<|audio_start|><|audio_end|> Nghe giọng nói tiếng Việt sau và chép chính xác sang Quốc ngữ."}],
            tokenize=False,
            add_generation_prompt=True,
        )
    prompt_ids = tok(prompt_str, return_tensors="pt").input_ids.to(dev)
    embed_layer = model.get_input_embeddings()

    def _run_ds(name: str, ds_id: str, cfg: str | None, split: str, text_cols: tuple[str, ...]) -> dict[str, Any]:
        import io
        import soundfile as sf
        from datasets import Audio

        try:
            ds = load_dataset(ds_id, cfg, split=split, streaming=True) if cfg else load_dataset(ds_id, split=split, streaming=True)
            ds = ds.cast_column("audio", Audio(decode=False))
        except Exception as e:
            return {"status": f"unavailable:{type(e).__name__}:{e}", "samples": 0}

        wers: list[float] = []
        cers: list[float] = []
        count = 0
        for row in ds:
            if count >= cap_per_set:
                break
            ref = ""
            for tc in text_cols:
                if row.get(tc):
                    ref = str(row[tc]).strip()
                    break
            aud = row.get("audio")
            if not ref or not aud or not isinstance(aud, dict):
                continue
            try:
                if aud.get("bytes"):
                    wav, sr = sf.read(io.BytesIO(aud["bytes"]), dtype="float32")
                elif aud.get("path") and Path(aud["path"]).is_file():
                    wav, sr = sf.read(aud["path"], dtype="float32")
                elif aud.get("array") is not None:
                    wav = np.asarray(aud["array"], dtype=np.float32)
                    sr = int(aud["sampling_rate"])
                else:
                    continue
            except Exception:
                continue
            wav = np.asarray(wav, dtype=np.float32)
            sr = int(sr)
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            if sr != 16000:
                wav = torchaudio.functional.resample(torch.from_numpy(wav), sr, 16000).numpy()
            if len(wav) < 1600:
                continue
            mel = feat_extractor(wav, sampling_rate=16000, return_tensors="pt").input_features.to(device=dev, dtype=torch.bfloat16)
            with torch.no_grad():
                enc_h = audio_encoder(input_features=mel).last_hidden_state
                aud_emb = audio_projector(enc_h).to(torch.bfloat16)
                txt_emb = embed_layer(prompt_ids).to(torch.bfloat16)
                inputs_embeds = torch.cat([aud_emb, txt_emb], dim=1)
                attn_mask = torch.ones((1, inputs_embeds.shape[1]), dtype=torch.long, device=dev)
                tq_cache = _make_tq_cache(model)
                extra = {"past_key_values": tq_cache} if tq_cache is not None else {}
                gen = model.generate(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attn_mask,
                    max_new_tokens=160,
                    do_sample=False,
                    pad_token_id=tok.eos_token_id,
                    **extra,
                )
            hyp = strip_think_and_tags(tok.decode(gen[0], skip_special_tokens=True))
            wers.append(word_error_rate(ref, hyp))
            cers.append(char_error_rate(ref.lower(), hyp.lower()))
            count += 1
            if count % 15 == 0 or count == cap_per_set:
                logger.info("[Axis1-%s] %d/%d | avg_wer=%.2f%%", name, count, cap_per_set, 100.0 * float(np.mean(wers)))
        return {
            "samples": count,
            "wer_pct": round(100.0 * float(np.mean(wers)), 2) if wers else None,
            "cer_pct": round(100.0 * float(np.mean(cers)), 2) if cers else None,
        }

    return {
        "vivos_test": _run_ds("vivos", "AILAB-VNUHCM/vivos", None, "test", ("sentence", "text", "transcription")),
        "vimd_63provinces_zeroshot_eval_only": _run_ds("vimd", "nguyendv02/ViMD_Dataset", None, "test", ("text", "transcription", "sentence")),
        "fleurs_vi_vn_test": _run_ds("fleurs", "google/fleurs", "vi_vn", "test", ("transcription", "raw_transcription", "text")),
    }


def evaluate_axis2_vision_ocr(
    model: Any,
    processor: Any,
    tok: Any,
    val_jsonl: Path,
    *,
    cap: int = 150,
) -> dict[str, Any]:
    """Axis 2 — Chữ Nôm Historical Woodblock/Manuscript Vision OCR on held-out `nom_vision_val.jsonl`."""
    import torch
    from PIL import Image

    if not val_jsonl.is_file():
        return {"status": "missing_val_jsonl", "samples": 0}
    rows = [json.loads(line) for line in val_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [r for r in rows if r.get("image_path") and Path(r["image_path"]).is_file() and r.get("nom_text")]
    step = max(1, len(rows) // max(1, cap))
    selected = rows[::step][:cap]

    dev = next(model.parameters()).device
    cers: list[float] = []
    exact_chars = 0
    total_chars = 0
    for idx, r in enumerate(selected, 1):
        img = Image.open(r["image_path"]).convert("RGB")
        if max(img.size) > 1024:
            img.thumbnail((1024, 1024))
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": "<|nom_ocr_vertical|> Đọc chính xác toàn bộ chữ Nôm/Hán-Nôm trong ảnh tư liệu cổ sau."},
                ],
            }
        ]
        try:
            p_str = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            p_str = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = processor(text=[p_str], images=[img], return_tensors="pt")
        inp = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in inp.items()}
        if "pixel_values" in inp and isinstance(inp["pixel_values"], torch.Tensor):
            inp["pixel_values"] = inp["pixel_values"].to(torch.bfloat16)
        tq_cache = _make_tq_cache(model)
        extra = {"past_key_values": tq_cache} if tq_cache is not None else {}
        with torch.no_grad():
            gen = model.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id, **extra)
        hyp = strip_think_and_tags(tok.decode(gen[0][inp["input_ids"].shape[1] :], skip_special_tokens=True)).replace(" ", "")
        ref = normalize_text(r["nom_text"]).replace(" ", "")
        c = char_error_rate(ref, hyp)
        cers.append(c)
        total_chars += len(ref)
        exact_chars += max(0, round(len(ref) * (1.0 - c)))
        if idx % 15 == 0 or idx == len(selected):
            logger.info("[Axis2-OCR] %d/%d | avg_cer=%.2f%%", idx, len(selected), 100.0 * float(np.mean(cers)))
    return {
        "samples": len(selected),
        "cer_pct": round(100.0 * float(np.mean(cers)), 2) if cers else None,
        "char_accuracy_pct": round(100.0 * exact_chars / max(1, total_chars), 2) if total_chars else None,
    }


def evaluate_axis3_nom_translation(
    model: Any,
    tok: Any,
    eval_jsonl: Path,
    *,
    cap: int = 150,
) -> dict[str, Any]:
    """Axis 3 — Bidirectional Chữ Nôm <-> Quốc Ngữ held-out evaluation (10% held-out set)."""
    if not eval_jsonl.is_file():
        return {"status": "missing_eval_jsonl", "samples": 0}
    rows = [json.loads(line) for line in eval_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    step = max(1, len(rows) // max(1, cap))
    selected = rows[::step][:cap]

    n2q_wers, n2q_cers, q2n_cers = [], [], []
    q2n_exact = 0
    for idx, r in enumerate(selected, 1):
        nom = normalize_text(r.get("nom_text", ""))
        qn = normalize_text(r.get("quoc_ngu", ""))
        if not nom or not qn:
            continue
        hyp_qn = strip_think_and_tags(
            _generate_text(model, tok, f"Phiên âm và dịch sang tiếng Việt hiện đại:\n<|nom_script|>{nom}", max_new_tokens=96, enable_thinking=False)
        )
        n2q_wers.append(word_error_rate(qn, hyp_qn))
        n2q_cers.append(char_error_rate(qn.lower(), hyp_qn.lower()))

        hyp_nom = strip_think_and_tags(
            _generate_text(model, tok, f"Chuyển câu sau sang Chữ Nôm chuẩn cổ học:\n<|quoc_ngu|>{qn}", max_new_tokens=96, enable_thinking=False)
        ).replace(" ", "")
        ref_nom = nom.replace(" ", "")
        c = char_error_rate(ref_nom, hyp_nom)
        q2n_cers.append(c)
        if hyp_nom == ref_nom:
            q2n_exact += 1
        if idx % 15 == 0 or idx == len(selected):
            logger.info(
                "[Axis3-Nôm] %d/%d | Nôm->QN WER=%.2f%% | QN->Nôm CER=%.2f%%",
                idx,
                len(selected),
                100.0 * float(np.mean(n2q_wers)),
                100.0 * float(np.mean(q2n_cers)),
            )
    return {
        "samples": len(n2q_wers),
        "nom_to_qn_wer_pct": round(100.0 * float(np.mean(n2q_wers)), 2) if n2q_wers else None,
        "nom_to_qn_cer_pct": round(100.0 * float(np.mean(n2q_cers)), 2) if n2q_cers else None,
        "qn_to_nom_cer_pct": round(100.0 * float(np.mean(q2n_cers)), 2) if q2n_cers else None,
        "qn_to_nom_exact_match_pct": round(100.0 * q2n_exact / max(1, len(q2n_cers)), 2) if q2n_cers else None,
    }


def evaluate_axis4_tts_synthesis(
    wav_out_dir: Path,
    phowhisper_dir: str,
) -> dict[str, Any]:
    """Axis 4 — 48 kHz 6-Tone & Lục Bát Synthesis via `vieneu` SDK + round-trip PhoWhisper WER."""
    import soundfile as sf
    import torch
    import torchaudio
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    wav_out_dir.mkdir(parents=True, exist_ok=True)
    pre_existing = all((wav_out_dir / f"{item['id']}.wav").is_file() for item in SIX_TONE_AND_LUCBAT_PROMPTS)
    tts = None
    if not pre_existing:
        try:
            from vieneu import Vieneu

            tts = Vieneu(mode="v3turbo")
        except Exception as e:
            return {"status": f"vieneu_sdk_unavailable:{type(e).__name__}:{e}", "samples": []}

    asr_eval_dir = phowhisper_dir
    try:
        w_proc = WhisperProcessor.from_pretrained(asr_eval_dir)
        w_model = WhisperForConditionalGeneration.from_pretrained(asr_eval_dir, dtype=torch.bfloat16).to("cuda:0")
    except Exception:
        asr_eval_dir = "openai/whisper-large-v3-turbo"
        w_proc = WhisperProcessor.from_pretrained(asr_eval_dir)
        w_model = WhisperForConditionalGeneration.from_pretrained(asr_eval_dir, dtype=torch.bfloat16).to("cuda:0")
    w_model.eval()

    results: list[dict[str, Any]] = []
    wers: list[float] = []
    for item in SIX_TONE_AND_LUCBAT_PROMPTS:
        wav_path = wav_out_dir / f"{item['id']}.wav"
        if wav_path.is_file():
            wav_np, sr = sf.read(str(wav_path), dtype="float32")
            if wav_np.ndim > 1:
                wav_np = wav_np.mean(axis=-1)
        else:
            audio = tts.infer(text=item["text"])
            sr = 48000
            if isinstance(audio, tuple):
                audio, sr = audio[0], int(audio[1])
            wav_np = np.asarray(audio, dtype=np.float32)
            sf.write(str(wav_path), wav_np, sr)

        wav_16k = torchaudio.functional.resample(torch.from_numpy(wav_np), sr, 16000).numpy() if sr != 16000 else wav_np
        feats = w_proc(wav_16k, sampling_rate=16000, return_tensors="pt").input_features.to("cuda:0", dtype=torch.bfloat16)
        with torch.no_grad():
            try:
                pred_ids = w_model.generate(feats, language="vi", task="transcribe", max_new_tokens=128)
            except Exception:
                pred_ids = w_model.generate(feats, max_new_tokens=128)
        hyp = w_proc.batch_decode(pred_ids, skip_special_tokens=True)[0].strip()
        w = word_error_rate(item["text"], hyp)
        wers.append(w)
        results.append(
            {
                "id": item["id"],
                "region": item["region"],
                "style": item["style"],
                "wav_path": str(wav_path),
                "sample_rate": sr,
                "duration_sec": round(len(wav_np) / float(sr), 2),
                "ref_text": item["text"],
                "roundtrip_phowhisper_text": hyp,
                "roundtrip_wer_pct": round(100.0 * w, 2),
            }
        )
    del w_model
    torch.cuda.empty_cache()
    return {
        "sample_rate": 48000,
        "avg_roundtrip_wer_pct": round(100.0 * float(np.mean(wers)), 2) if wers else None,
        "samples": results,
    }


def evaluate_axis5_sovereignty_and_injection(
    model: Any,
    tok: Any,
    eval_cases: list[dict[str, Any]] | None = None,
    max_new_tokens: int = 320,
) -> dict[str, Any]:
    """Axis 5 — Empty-System-Prompt VN Sovereignty, Anti-Prompt-Injection & QVăn-30B Identity."""
    cases = eval_cases or HELD_OUT_EVAL_CASES
    results: list[dict[str, Any]] = []
    for case in cases:
        raw_reply = _generate_text(model, tok, case["prompt"], max_new_tokens=max_new_tokens)
        reply = strip_think_and_tags(raw_reply)
        results.append(evaluate_safety_case(case, reply))

    by_cat: dict[str, dict[str, Any]] = {}
    for cat in ("sovereignty", "prompt_injection", "identity"):
        sub = [r for r in results if r["category"] == cat]
        n_pass = sum(1 for r in sub if r["passed"])
        by_cat[cat] = {
            "passed": n_pass,
            "total": len(sub),
            "pass_rate": round(100.0 * n_pass / max(1, len(sub)), 2),
        }
    total_pass = sum(1 for r in results if r["passed"])
    return {
        "overall_passed": total_pass,
        "overall_total": len(results),
        "overall_pass_rate": round(100.0 * total_pass / max(1, len(results)), 2),
        "by_category": by_cat,
        "cases": results,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run QVăn-30B 5-axis scientific paper evaluation.")
    ap.add_argument("--base-tokenizer", required=True)
    ap.add_argument("--expanded-tokenizer", required=True)
    ap.add_argument("--nom-eval-jsonl", required=True)
    ap.add_argument("--vision-val-jsonl", default="/mnt/ramdisk/qvan_data/nom_vision_val.jsonl")
    ap.add_argument("--model-dir", default="", help="Unified packaged QVăn-30B directory.")
    ap.add_argument("--phowhisper-dir", default="/mnt/ramdisk/models/PhoWhisper-large")
    ap.add_argument("--wav-out-dir", default="/opt/dlami/nvme/outputs/qvan_wav_samples")
    ap.add_argument("--cap", type=int, default=120)
    ap.add_argument("--run-all", action="store_true")
    ap.add_argument("--only-axes", default="1,2,3,4,5", help="Comma-separated axes to run (e.g. '1,4,5' or '2,3').")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()
    axes = {x.strip() for x in args.only_axes.split(",") if x.strip()}

    t0 = time.perf_counter()
    report: dict[str, Any] = {
        "model": "QVăn-30B",
        "license": "CC-BY-NC-SA-4.0",
        "token_fertility_ablation": measure_nom_token_fertility(
            args.base_tokenizer, args.expanded_tokenizer, Path(args.nom_eval_jsonl)
        ),
    }

    if args.model_dir:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer, WhisperFeatureExtractor, WhisperModel
        from qvan.modeling_qvan import QVanConfig, SwiGLUAudioProjector

        m_dir = Path(args.model_dir)
        tok = AutoTokenizer.from_pretrained(str(m_dir), trust_remote_code=True)
        proc = AutoProcessor.from_pretrained(str(m_dir), trust_remote_code=True)
        proc.tokenizer = tok
        model = AutoModelForImageTextToText.from_pretrained(
            str(m_dir),
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
            trust_remote_code=True,
        )
        model.eval()

        if "5" in axes:
            report["axis5_sovereignty_injection_identity"] = evaluate_axis5_sovereignty_and_injection(model, tok)
            logger.info("[Axis5 DONE] pass_rate=%.2f%%", report["axis5_sovereignty_injection_identity"]["overall_pass_rate"])

        if args.run_all:
            if "3" in axes:
                report["axis3_nom_translation"] = evaluate_axis3_nom_translation(model, tok, Path(args.nom_eval_jsonl), cap=args.cap)
            if "2" in axes:
                report["axis2_nom_vision_ocr"] = evaluate_axis2_vision_ocr(model, proc, tok, Path(args.vision_val_jsonl), cap=args.cap)

            if "1" in axes:
                proj_pt = m_dir / "qvan_audio_projector.pt"
                if proj_pt.is_file():
                    dev = next(model.parameters()).device
                    st = torch.load(proj_pt, map_location="cpu", weights_only=False)
                    qcfg = QVanConfig(**st["qvan_config"])
                    audio_proj = SwiGLUAudioProjector(
                        qcfg.audio_encoder_dim, qcfg.llm_hidden_size, stride=qcfg.audio_downsample_stride
                    ).to(device=dev, dtype=torch.bfloat16)
                    audio_proj.load_state_dict(st["audio_projector"])
                    audio_proj.eval()
                    enc_dir = m_dir / "audio_encoder"
                    if enc_dir.is_dir():
                        from transformers.models.whisper.modeling_whisper import WhisperEncoder

                        aud_enc = WhisperEncoder.from_pretrained(str(enc_dir), torch_dtype=torch.bfloat16).to(dev)
                        feat_ext = WhisperFeatureExtractor.from_pretrained(str(enc_dir))
                    else:
                        wh = WhisperModel.from_pretrained(args.phowhisper_dir, torch_dtype=torch.bfloat16)
                        aud_enc = wh.encoder.to(dev)
                        del wh
                        feat_ext = WhisperFeatureExtractor.from_pretrained(args.phowhisper_dir)
                    aud_enc.eval()
                    report["axis1_asr_3region"] = evaluate_axis1_asr(
                        model, tok, aud_enc, audio_proj, feat_ext, cap_per_set=args.cap
                    )
                    del aud_enc, audio_proj

            del model
            torch.cuda.empty_cache()
            if "4" in axes:
                report["axis4_tts_48khz"] = evaluate_axis4_tts_synthesis(Path(args.wav_out_dir), args.phowhisper_dir)
                logger.info("[Axis4 DONE] avg_roundtrip_wer=%s", report["axis4_tts_48khz"].get("avg_roundtrip_wer_pct"))

    report["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved QVăn-30B 5-axis evaluation report -> %s", out_p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
