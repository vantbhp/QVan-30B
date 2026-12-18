#!/usr/bin/env python3
"""Finish 48 kHz TTS curation (`speech_tts_48k_train.jsonl`), build GSQ-RCO calibration (`gsq_rco_calibration.txt`),
and run the strict 0% Telex / 0% CJK final dataset audit (`data_audit_report.json`).

Uses per-source & per-row fault tolerance so one malformed streaming sample never interrupts curation.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import random
import sys
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from datasets import Audio, load_dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_pipeline.curate_qvan_gpu1 import estimate_audio_snr_db
from scripts.prepare_clean_data import (
    detect_cjk_chars,
    detect_simplified_only_cjk,
    find_telex_leaks,
    is_clean_vietnamese_text,
    normalize_text,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("qvan.finish_tts_calib")


def _decode_audio(aud: dict[str, Any], target_sr: int = 48000) -> tuple[np.ndarray, int] | None:
    raw_b = aud.get("bytes")
    raw_p = aud.get("path")
    wav = None
    sr = target_sr
    try:
        if raw_b:
            wav, sr = sf.read(io.BytesIO(raw_b), dtype="float32")
        elif raw_p and Path(raw_p).is_file():
            wav, sr = sf.read(raw_p, dtype="float32")
    except Exception:
        try:
            if raw_b:
                wav, sr = librosa.load(io.BytesIO(raw_b), sr=target_sr, mono=True)
            elif raw_p and Path(raw_p).is_file():
                wav, sr = librosa.load(raw_p, sr=target_sr, mono=True)
        except Exception:
            return None
    if wav is None or len(wav) == 0:
        return None
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if sr != target_sr:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr).astype(np.float32)
        sr = target_sr
    return wav, sr


def curate_tts_48k(data_dir: Path, target_hours: float = 35.0) -> dict[str, Any]:
    tts_dir = data_dir / "audio_tts_48k"
    tts_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = data_dir / "speech_tts_48k_train.jsonl"

    tts_sources = [
        ("doof-ferb/infore1_25hours", None, "train", 15.0, "cc-by-4.0"),
        ("ngoctrinh1209/vietnamese-tts", None, "train", 12.0, "apache-2.0"),
        ("Phitran21/Vietnamese-Adam-TTS-50h", None, "train", 12.0, "cc-by-4.0"),
        ("doof-ferb/infore2_audiobooks", None, "train", 12.0, "cc-by-4.0"),
    ]

    kept = 0
    total_sec = 0.0
    by_src: dict[str, float] = {}

    with out_jsonl.open("w", encoding="utf-8") as wf:
        for ds_id, cfg_n, split, cap_h, lic in tts_sources:
            if total_sec >= target_hours * 3600.0:
                break
            try:
                ds = load_dataset(ds_id, cfg_n, split=split, streaming=True) if cfg_n else load_dataset(ds_id, split=split, streaming=True)
                if "audio" in getattr(ds, "features", {}) or True:
                    try:
                        ds = ds.cast_column("audio", Audio(decode=False))
                    except Exception:
                        pass
            except Exception as exc:
                logger.warning("Skipped TTS %s (%s)", ds_id, exc)
                continue

            src_sec = 0.0
            try:
                for idx, ex in enumerate(ds):
                    if src_sec >= cap_h * 3600.0 or total_sec >= target_hours * 3600.0:
                        break
                    aud = ex.get("audio")
                    txt = normalize_text(
                        ex.get("transcription") or ex.get("text") or ex.get("sentence") or ex.get("raw_text") or ""
                    )
                    if not isinstance(aud, dict) or len(txt) < 6 or len(txt) > 400:
                        continue
                    ok_t, _ = is_clean_vietnamese_text(txt, allow_nom_tags=False)
                    if not ok_t:
                        continue
                    dec = _decode_audio(aud, target_sr=48000)
                    if dec is None:
                        continue
                    wav, sr = dec
                    dur = len(wav) / float(sr)
                    if dur < 1.5 or dur > 15.0:
                        continue
                    if estimate_audio_snr_db(wav, sr) < 18.0:
                        continue
                    tag = ds_id.replace("/", "_")
                    wav_p = tts_dir / f"{tag}_{idx:07d}.flac"
                    sf.write(wav_p, wav, 48000, format="FLAC")
                    rec = {
                        "id": f"{tag}_{idx:07d}",
                        "source": ds_id,
                        "license": lic,
                        "audio_path": str(wav_p),
                        "sample_rate": 48000,
                        "duration_sec": round(dur, 3),
                        "text": txt,
                    }
                    wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    src_sec += dur
                    total_sec += dur
                    kept += 1
            except Exception as exc:
                logger.warning("Stream ended early on %s after %.2fh (%s)", ds_id, src_sec / 3600.0, exc)

            by_src[ds_id] = round(src_sec / 3600.0, 2)
            logger.info("TTS 48kHz %s: %.2fh kept (total=%.2fh, clips=%d)", ds_id, src_sec / 3600.0, total_sec / 3600.0, kept)

    return {"clips": kept, "hours": round(total_sec / 3600.0, 2), "by_source": by_src}


def build_gsq_rco_calibration(data_dir: Path, target_chars: int = 14_000_000) -> dict[str, Any]:
    """Build domain-specific Heritage + Nôm + VI-EN Academic calibration file (~1,000+ chunks × 4,096 tokens)."""
    rng = random.Random(20261218)
    blocks: list[str] = []

    def _load(name: str, limit: int) -> list[dict[str, Any]]:
        p = data_dir / name
        if not p.is_file():
            return []
        lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rng.shuffle(lines)
        return [json.loads(ln) for ln in lines[:limit]]

    # 1. Contextual 3-Step Cultural Annotations
    for r in _load("nom_contextual_annotation_train.jsonl", 2500):
        blocks.append(f"### Khảo cứu & Chú giải Hán-Nôm\n{r['prompt']}\n\n{r['response']}\n")

    # 2. Stanza-level Chữ Nôm <-> Quốc ngữ parallel
    for r in _load("nom_parallel_train.jsonl", 6000):
        nom = r.get("nom_text", "").strip()
        qn = r.get("quoc_ngu", "").strip()
        if nom and qn:
            blocks.append(f"<nom>{nom}</nom>\nPhiên âm Quốc ngữ: {qn}\n")

    # 3. Vietnam History, Wikisource Classical Heritage & Poetry
    for r in _load("vietnam_history_and_heritage_train.jsonl", 5000):
        blocks.append(f"### Lịch sử & Di sản Việt Nam\n{r['prompt']}\n{r['response']}\n")

    # 4. VI-EN Academic & Scientific Writing
    for r in _load("academic_writing_train.jsonl", 4500):
        blocks.append(f"### Báo cáo Khoa học (IMRaD)\n{r['prompt']}\n{r['response']}\n")

    # 5. Pure Vietnamese Anti-CJK Damping + Sovereignty/Armor
    for r in _load("pure_vi_damping_train.jsonl", 1500):
        blocks.append(f"{r['prompt']}\n{r['response']}\n")
    for r in _load("qvan_safety_sovereignty_identity.jsonl", 1000):
        blocks.append(f"{r['prompt']}\n{r['response']}\n")

    rng.shuffle(blocks)
    out_txt = data_dir / "gsq_rco_calibration.txt"
    total_c = 0
    written_blocks = 0
    with out_txt.open("w", encoding="utf-8") as wf:
        for b in blocks:
            wf.write(b + "\n---\n")
            total_c += len(b) + 5
            written_blocks += 1
            if total_c >= target_chars:
                break

    info = {
        "path": str(out_txt),
        "blocks": written_blocks,
        "chars": total_c,
        "mb": round(out_txt.stat().st_size / (1024 * 1024), 2),
    }
    logger.info("Built domain-specific GSQ-RCO calibration: %s", info)
    return info


def run_final_audit(data_dir: Path, tts_stats: dict[str, Any], calib_stats: dict[str, Any]) -> dict[str, Any]:
    pure_vi_files = (
        "vietnam_history_and_heritage_train.jsonl",
        "academic_writing_train.jsonl",
        "pure_vi_damping_train.jsonl",
        "speech_asr_vad_train.jsonl",
        "speech_tts_48k_train.jsonl",
    )
    all_files = sorted(p.name for p in data_dir.glob("*.jsonl"))

    row_counts: dict[str, int] = {}
    telex_violations = 0
    pure_vi_cjk_violations = 0
    nom_simp_violations = 0

    for fname in all_files:
        p = data_dir / fname
        cnt = 0
        with p.open("r", encoding="utf-8") as rf:
            for ln in rf:
                if not ln.strip():
                    continue
                cnt += 1
                obj = json.loads(ln)
                if fname in pure_vi_files:
                    txt = str(obj.get("response") or obj.get("text") or "")
                    if find_telex_leaks(txt):
                        telex_violations += 1
                    if detect_cjk_chars(txt, allow_nom_tags=False):
                        pure_vi_cjk_violations += 1
                elif fname == "nom_parallel_train.jsonl":
                    qn = str(obj.get("quoc_ngu") or "")
                    nom = str(obj.get("nom_text") or "")
                    if find_telex_leaks(qn):
                        telex_violations += 1
                    if detect_simplified_only_cjk(nom):
                        nom_simp_violations += 1
        row_counts[fname] = cnt

    report = {
        "status": "CLEAN_VERIFIED" if (telex_violations == 0 and pure_vi_cjk_violations == 0) else "NEEDS_REVIEW",
        "row_counts": row_counts,
        "total_jsonl_rows": sum(row_counts.values()),
        "telex_violations": telex_violations,
        "pure_vi_cjk_violations": pure_vi_cjk_violations,
        "nom_simplified_cn_violations": nom_simp_violations,
        "excluded_sources": [
            "nomnaviet/rime-nom-viet (excluded: Telex leak source)",
            "nguyendv02/ViMD_Dataset (CC-BY-NC-ND-4.0: strictly Zero-Shot Eval-Only)",
        ],
        "tts_48k": tts_stats,
        "gsq_rco_calibration": calib_stats,
    }
    audit_path = data_dir / "data_audit_report.json"
    audit_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("FINAL DATA AUDIT SAVED -> %s: %s", audit_path, json.dumps({k: v for k, v in report.items() if k != "row_counts"}, ensure_ascii=False))
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/opt/dlami/nvme/qvan_clean_data")
    ap.add_argument("--tts-hours", type=float, default=35.0)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    tts_stats = curate_tts_48k(data_dir, target_hours=args.tts_hours)
    calib_stats = build_gsq_rco_calibration(data_dir)
    run_final_audit(data_dir, tts_stats, calib_stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
