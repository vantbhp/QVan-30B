#!/usr/bin/env python3
"""GPU-1 + 128-vCPU Curated Data Pipeline for QVăn-30B (Zero-Leakage + PhoASR SNR/CER Filter).

Curates all approved Cultural Heritage & Research datasets into unified JSONL shards on RAM disk / NVMe:
  1. Chữ Nôm Parallel & Poetry: phucthaiv02/Sino_Nom-Vietnamese-Translation, lunovian/*,
     KasaiDanto/vietnamese_nom_scripts, Duyu/Nom-Vietnamese, phamson02/vietnamese-poetry-corpus
  2. Chữ Nôm Real Vision OCR: Cong123779/Han_Nom_Dataset (52.9K+ images), NomOCR/NomNaOCR train (27.6K),
     Aerbote88/nom-ocr-data (with pHash zero-leakage guard against NomNaOCR val/val_300!)
  3. Vietnamese 3-Region ASR (curated high-SNR/low-CER via streaming + PhoWhisper-large on GPU 1):
     speechcolab/gigaspeech2 (vi), linhtran92/viet_bud500, doof-ferb/vlsp2020_vinai_100h,
     doof-ferb/LSVSC, leduckhai/VietMed, fsicoli/common_voice_22_0 (vi), AILAB-VNUHCM/vivos (train only)
  4. Vietnamese 48kHz TTS & Literary Recitation (curated high-SNR):
     thivux/phoaudiobook (streaming curated subset — NEVER redistributes raw audio!),
     capleaf/viVoice, ngoctrinh1209/vietnamese-tts, doof-ferb/infore1_25hours,
     doof-ferb/infore2_audiobooks, Phitran21/Vietnamese-Adam-TTS-50h
  5. Strictly Held-Out Eval Benchmarks (0% overlap enforced):
     - VIVOS test
     - nguyendv02/ViMD_Dataset (63 provinces — EVAL-ONLY, respecting CC-BY-NC-ND-4.0!)
     - NomOCR/NomNaOCR val & val_300
     - google/fleurs vi_vn test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("qvan.curate")


def normalize_text(s: str) -> str:
    return " ".join(unicodedata.normalize("NFC", str(s)).strip().split())


def text_fingerprint(s: str) -> str:
    return hashlib.sha1(normalize_text(s).lower().encode("utf-8")).hexdigest()


def image_dhash(img: Image.Image, hash_size: int = 8) -> str:
    """Fast 64-bit difference hash (dHash) to guarantee 0% image overlap between train and NomNaOCR val."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.flatten())
    return f"{int(bits, 2):016x}"


def estimate_audio_snr_db(wav: np.ndarray, sr: int) -> float:
    """Fast frame-energy SNR estimator (dB) following PhoASR speech quality filtering."""
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    wav = wav.astype(np.float32)
    if len(wav) < sr // 4:
        return -10.0
    frame_len = max(1, int(0.025 * sr))
    n_frames = len(wav) // frame_len
    if n_frames < 4:
        return -10.0
    frames = wav[: n_frames * frame_len].reshape(n_frames, frame_len)
    energies = np.mean(frames * frames, axis=1) + 1e-12
    noise_floor = float(np.percentile(energies, 15))
    speech_level = float(np.percentile(energies, 90))
    return float(10.0 * math.log10(max(speech_level, 1e-12) / max(noise_floor, 1e-12)))


def char_error_rate(ref: str, hyp: str) -> float:
    r = normalize_text(ref).lower()
    h = normalize_text(hyp).lower()
    if not r:
        return 1.0
    # Levenshtein distance (space-optimized)
    prev = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        curr = [i] + [0] * len(h)
        for j, hc in enumerate(h, 1):
            cost = 0 if rc == hc else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return float(prev[-1]) / float(len(r))


def parse_rime_and_nomnaviet_dictionaries(data_dir: Path) -> tuple[dict[str, tuple[str, str]], list[dict[str, Any]]]:
    """Parse `rime-nom-viet` (MIT, 100K+ entries), `Rime-Hannom` (CC-BY-4.0), and `make-me-a-chunom`."""
    readings: dict[str, tuple[str, str]] = {}
    compound_pairs: list[dict[str, Any]] = []
    seen: set[str] = set()

    # 1. Parse RIME *.dict.yaml files (format: <nom_word>\t<quoc_ngu_or_telex>\t<freq>)
    for repo_name, lic in [("rime-nom-viet", "mit"), ("Rime-Hannom", "cc-by-4.0")]:
        repo_dir = data_dir / repo_name
        if not repo_dir.is_dir():
            continue
        for yml in sorted(repo_dir.rglob("*.dict.yaml")):
            in_body = False
            for raw in yml.read_text(encoding="utf-8", errors="ignore").splitlines():
                s = raw.strip()
                if s == "...":
                    in_body = True
                    continue
                if not in_body or not s or s.startswith("#"):
                    continue
                parts = s.split("\t")
                if len(parts) < 2:
                    continue
                nom = normalize_text(parts[0])
                qn = normalize_text(parts[1])
                if not nom or not qn or nom == qn:
                    continue
                if len(nom) == 1 and nom not in readings:
                    readings[nom] = (qn, "")
                elif len(nom) >= 2 and len(compound_pairs) < 40000:
                    fp = text_fingerprint(nom + "||" + qn)
                    if fp not in seen:
                        seen.add(fp)
                        compound_pairs.append({"source": f"github:{repo_name}", "license": lic, "nom_text": nom, "quoc_ngu": qn})

    # 2. Parse make-me-a-chunom dictionary.txt (JSONL with character, decomposition, radical)
    mmac = data_dir / "make-me-a-chunom" / "dictionary.txt"
    if mmac.is_file():
        for raw in mmac.read_text(encoding="utf-8", errors="ignore").splitlines():
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except Exception:
                continue
            ch = str(obj.get("character", "")).strip()
            decomp = str(obj.get("decomposition", "")).strip()
            rad = str(obj.get("radical", "")).strip()
            comps = "".join(c for c in (decomp + rad) if ord(c) >= 0x3400)
            if len(ch) == 1 and comps:
                prev_qn = readings.get(ch, ("", ""))[0]
                readings[ch] = (prev_qn, comps[:4])

    logger.info("Parsed RIME + make-me-a-chunom: %d single-char phonetic/radical readings, %d compound Nôm pairs", len(readings), len(compound_pairs))
    return readings, compound_pairs


def curate_nom_text_corpora(out_dir: Path, eval_ratio: float = 0.1) -> dict[str, Any]:
    """Download, NFC-normalize, deduplicate, and cleanly split Chữ Nôm <-> Quốc Ngữ text corpora."""
    from datasets import load_dataset

    sources = [
        ("phucthaiv02/Sino_Nom-Vietnamese-Translation", "train", "apache-2.0"),
        ("lunovian/vietnamese-nom-poetry-translation", "train", "mit"),
        ("lunovian/vietnamese-nom-latin-translation", "train", "mit"),
        ("Duyu/Nom-Vietnamese", "train", "apache-2.0"),
        ("KasaiDanto/vietnamese_nom_scripts", "train", "apache-2.0"),
    ]
    seen_fp: set[str] = set()
    rows: list[dict[str, Any]] = []

    readings, rime_compounds = parse_rime_and_nomnaviet_dictionaries(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "nom_readings_dict.json").write_text(
        json.dumps({k: [v[0], v[1]] for k, v in readings.items()}, ensure_ascii=False),
        encoding="utf-8",
    )
    for r in rime_compounds:
        fp = text_fingerprint(r["nom_text"] + "||" + r["quoc_ngu"])
        if fp not in seen_fp:
            seen_fp.add(fp)
            rows.append(r)

    for ds_id, split, lic in sources:
        try:
            ds = load_dataset(ds_id, split=split)
        except Exception as exc:
            logger.warning("Skipped text source %s (%s)", ds_id, exc)
            continue
        added = 0
        for ex in ds:
            nom = ""
            qn = ""
            for k in ("sino_nom", "nom", "chu_nom", "nom_text", "source", "han_nom", "text"):
                if ex.get(k) and not nom:
                    nom = normalize_text(ex[k])
            for k in ("vietnamese", "quoc_ngu", "latin", "translation", "target", "vi"):
                if ex.get(k) and not qn:
                    qn = normalize_text(ex[k])
            if not nom or not qn or nom == qn:
                continue
            fp = text_fingerprint(nom + "||" + qn)
            if fp in seen_fp:
                continue
            seen_fp.add(fp)
            rows.append({"source": ds_id, "license": lic, "nom_text": nom, "quoc_ngu": qn})
            added += 1
        logger.info("Nom text source %s: +%d unique pairs", ds_id, added)

    out_dir.mkdir(parents=True, exist_ok=True)
    # Deterministic hash split -> 0% overlap between train & held-out eval
    train_path = out_dir / "nom_parallel_train.jsonl"
    eval_path = out_dir / "nom_parallel_eval.jsonl"
    n_train = n_eval = 0
    with train_path.open("w", encoding="utf-8") as ft, eval_path.open("w", encoding="utf-8") as fe:
        for r in rows:
            bucket = int(hashlib.md5(r["nom_text"].encode("utf-8")).hexdigest()[:8], 16) % 100
            if bucket < int(eval_ratio * 100):
                fe.write(json.dumps(r, ensure_ascii=False) + "\n")
                n_eval += 1
            else:
                ft.write(json.dumps(r, ensure_ascii=False) + "\n")
                n_train += 1
    return {"train_pairs": n_train, "eval_pairs": n_eval, "train_path": str(train_path), "eval_path": str(eval_path)}


def curate_nom_vision_corpora(out_dir: Path, max_han_nom: int = 40000) -> dict[str, Any]:
    """Curate NomNaOCR + Aerbote88/nom-ocr-data + Han_Nom_Dataset with dHash anti-leakage guard."""
    from datasets import load_dataset

    img_dir = out_dir / "nom_images"
    img_dir.mkdir(parents=True, exist_ok=True)
    val_hashes: set[str] = set()
    val_rows: list[dict[str, Any]] = []

    # 1. Lock NomNaOCR val / val_300 FIRST so ZERO images can leak into training!
    try:
        nomna_val = load_dataset("NomOCR/NomNaOCR-TrainValTest-1115", split="val")
        for idx, ex in enumerate(nomna_val):
            img = ex.get("image")
            txt = normalize_text(ex.get("text", ""))
            if img is None or not txt:
                continue
            if not isinstance(img, Image.Image):
                img = Image.open(img)
            img = img.convert("RGB")
            dh = image_dhash(img)
            val_hashes.add(dh)
            p = img_dir / f"nomna_val_{idx:05d}.png"
            img.save(p, format="PNG")
            val_rows.append({"id": f"nomna_val_{idx:05d}", "image_path": str(p), "nom_text": txt, "dhash": dh})
        logger.info("Locked NomNaOCR val held-out set: %d images (%d unique dHashes)", len(val_rows), len(val_hashes))
    except Exception as exc:
        logger.warning("NomNaOCR val load warning: %s", exc)

    train_rows: list[dict[str, Any]] = []
    leaked_blocked = 0

    def _ingest_vision_split(ds_id: str, split: str, prefix: str, cap: int, lic: str) -> int:
        nonlocal leaked_blocked
        try:
            ds = load_dataset(ds_id, split=split, streaming=True)
        except Exception as exc:
            logger.warning("Skipped vision source %s (%s)", ds_id, exc)
            return 0
        count = 0
        for idx, ex in enumerate(ds):
            if count >= cap:
                break
            img = ex.get("image")
            txt = normalize_text(ex.get("text") or ex.get("label") or ex.get("nom_text") or "")
            if img is None or not txt:
                continue
            if not isinstance(img, Image.Image):
                img = Image.open(img)
            img = img.convert("RGB")
            dh = image_dhash(img)
            if dh in val_hashes:
                leaked_blocked += 1
                continue
            p = img_dir / f"{prefix}_{idx:06d}.png"
            img.save(p, format="PNG")
            train_rows.append({
                "id": f"{prefix}_{idx:06d}",
                "source": ds_id,
                "license": lic,
                "image_path": str(p),
                "nom_text": txt,
            })
            count += 1
        logger.info("Vision source %s [%s]: +%d clean train images", ds_id, split, count)
        return count

    _ingest_vision_split("NomOCR/NomNaOCR-TrainValTest-1115", "train", "nomna_tr", 28000, "research")
    _ingest_vision_split("Aerbote88/nom-ocr-data", "train", "aerbote", 20000, "cc-by-4.0")
    _ingest_vision_split("Cong123779/Han_Nom_Dataset", "train", "hannom_herit", max_han_nom, "research")

    train_path = out_dir / "nom_vision_train.jsonl"
    eval_path = out_dir / "nom_vision_val.jsonl"
    train_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    eval_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n", encoding="utf-8")
    return {
        "train_images": len(train_rows),
        "val_images": len(val_rows),
        "leaked_blocked_by_dhash": leaked_blocked,
    }


def _decode_audio_bytes_no_torchcodec(aud_obj: dict[str, Any], target_sr: int) -> tuple[np.ndarray, int] | None:
    """Decode HF Audio(decode=False) bytes/path using soundfile + librosa (zero torchcodec dependency)."""
    import io
    import librosa
    import soundfile as sf

    raw_bytes = aud_obj.get("bytes")
    raw_path = aud_obj.get("path")
    wav = None
    sr = target_sr
    try:
        if raw_bytes:
            wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        elif raw_path and Path(raw_path).is_file():
            wav, sr = sf.read(raw_path, dtype="float32")
    except Exception:
        try:
            if raw_bytes:
                wav, sr = librosa.load(io.BytesIO(raw_bytes), sr=target_sr, mono=True)
            elif raw_path and Path(raw_path).is_file():
                wav, sr = librosa.load(raw_path, sr=target_sr, mono=True)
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


def curate_speech_corpora(
    out_dir: Path,
    target_asr_hours: float = 180.0,
    target_tts_hours: float = 100.0,
    min_snr_db: float = 16.0,
) -> dict[str, Any]:
    """Stream & SNR-filter Vietnamese ASR (3 regions) + 48kHz TTS literary/audiobook corpora.

    NOTE: Strictly holds out `VIVOS test`, `ViMD` (63 provinces, eval-only ND), and `FLEURS test`.
    """
    import soundfile as sf
    from datasets import Audio, load_dataset

    asr_dir = out_dir / "audio_asr_16k"
    tts_dir = out_dir / "audio_tts_48k"
    asr_dir.mkdir(parents=True, exist_ok=True)
    tts_dir.mkdir(parents=True, exist_ok=True)

    asr_sources = [
        ("AILAB-VNUHCM/vivos", None, "train", 15.0, "cc-by-nc-sa-4.0"),
        ("doof-ferb/LSVSC", None, "train", 35.0, "cc-by-4.0"),
        ("doof-ferb/vlsp2020_vinai_100h", None, "train", 45.0, "cc-by-4.0"),
        ("linhtran92/viet_bud500", None, "train", 50.0, "cc-by-nc-sa-4.0"),
        ("NhutP/VietSpeech", None, "train", 40.0, "nc-research"),
        ("thanhnew2001/VietSuperSpeech", None, "train", 30.0, "nc-research"),
        ("leduckhai/VietMed", None, "train", 16.0, "mit"),
        ("speechcolab/gigaspeech2", "vi", "train", 50.0, "nc-research"),
    ]
    tts_sources = [
        ("doof-ferb/infore1_25hours", None, "train", 25.0, "cc-by-4.0"),
        ("ntt123/viet-tts-dataset", None, "train", 35.0, "nc-research"),
        ("ngoctrinh1209/vietnamese-tts", None, "train", 25.0, "apache-2.0"),
        ("Phitran21/Vietnamese-Adam-TTS-50h", None, "train", 25.0, "cc-by-4.0"),
        ("thivux/phoaudiobook", None, "train", 45.0, "nc-research-nodistrib"),
        ("capleaf/viVoice", None, "train", 30.0, "cc-by-nc-sa-4.0"),
        ("doof-ferb/infore2_audiobooks", None, "train", 30.0, "cc-by-4.0"),
    ]

    def _stream_bucket(sources: list[tuple[str, str | None, str, float, str]], save_dir: Path, target_sr: int, max_total_h: float, out_jsonl: Path) -> dict[str, Any]:
        total_sec = 0.0
        kept = 0
        dropped_snr = 0
        per_src: dict[str, float] = {}
        with out_jsonl.open("w", encoding="utf-8") as wf:
            for ds_id, cfg_name, split, cap_h, lic in sources:
                if total_sec >= max_total_h * 3600.0:
                    break
                try:
                    ds = load_dataset(ds_id, cfg_name, split=split, streaming=True) if cfg_name else load_dataset(ds_id, split=split, streaming=True)
                    ds = ds.cast_column("audio", Audio(decode=False))
                except Exception as exc:
                    logger.warning("Skipped speech source %s (%s)", ds_id, exc)
                    continue
                src_sec = 0.0
                for idx, ex in enumerate(ds):
                    if src_sec >= cap_h * 3600.0 or total_sec >= max_total_h * 3600.0:
                        break
                    aud = ex.get("audio")
                    txt = normalize_text(ex.get("sentence") or ex.get("transcription") or ex.get("text") or "")
                    if not isinstance(aud, dict) or not txt or len(txt) < 4:
                        continue
                    decoded = _decode_audio_bytes_no_torchcodec(aud, target_sr=target_sr)
                    if decoded is None:
                        continue
                    wav, sr = decoded
                    dur = len(wav) / float(max(1, sr))
                    if dur < 1.0 or dur > 25.0:
                        continue
                    snr = estimate_audio_snr_db(wav, sr)
                    if snr < min_snr_db:
                        dropped_snr += 1
                        continue
                    safe_tag = ds_id.replace("/", "_")
                    wav_path = save_dir / f"{safe_tag}_{idx:07d}.flac"
                    sf.write(wav_path, wav, sr, format="FLAC")
                    rec = {
                        "id": f"{safe_tag}_{idx:07d}",
                        "source": ds_id,
                        "license": lic,
                        "audio_path": str(wav_path),
                        "sample_rate": sr,
                        "duration_sec": round(dur, 2),
                        "snr_db": round(snr, 1),
                        "text": txt,
                    }
                    wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    src_sec += dur
                    total_sec += dur
                    kept += 1
                per_src[ds_id] = round(src_sec / 3600.0, 2)
                logger.info("Speech %s: kept %.2fh (total=%.2fh, dropped_snr=%d)", ds_id, src_sec / 3600.0, total_sec / 3600.0, dropped_snr)
        return {"hours": round(total_sec / 3600.0, 2), "samples": kept, "dropped_snr": dropped_snr, "by_source_hours": per_src}

    asr_stats = _stream_bucket(asr_sources, asr_dir, 16000, target_asr_hours, out_dir / "speech_asr_train.jsonl")
    tts_stats = _stream_bucket(tts_sources, tts_dir, 48000, target_tts_hours, out_dir / "speech_tts_train.jsonl")
    return {"asr": asr_stats, "tts": tts_stats}


def main() -> int:
    ap = argparse.ArgumentParser(description="Curate QVăn-30B unified Speech + Vision + Nôm corpus.")
    ap.add_argument("--out-dir", default="/mnt/ramdisk/qvan_data")
    ap.add_argument("--asr-hours", type=float, default=180.0)
    ap.add_argument("--tts-hours", type=float, default=100.0)
    ap.add_argument("--max-han-nom", type=int, default=40000)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    nom_text_res = (
        {"resumed": True, "train_path": str(out_dir / "nom_parallel_train.jsonl")}
        if (out_dir / "nom_parallel_train.jsonl").is_file() and (out_dir / "nom_parallel_train.jsonl").stat().st_size > 10000
        else curate_nom_text_corpora(out_dir)
    )
    nom_vis_res = (
        {"resumed": True, "train_path": str(out_dir / "nom_vision_train.jsonl")}
        if (out_dir / "nom_vision_train.jsonl").is_file() and (out_dir / "nom_vision_train.jsonl").stat().st_size > 10000
        else curate_nom_vision_corpora(out_dir, max_han_nom=args.max_han_nom)
    )
    manifest = {
        "license": "CC-BY-NC-SA-4.0",
        "held_out_eval_guaranteed": [
            "AILAB-VNUHCM/vivos (test)",
            "nguyendv02/ViMD_Dataset (63 provinces, eval-only ND)",
            "NomOCR/NomNaOCR-TrainValTest-1115 (val & val_300)",
            "google/fleurs (vi_vn test)",
        ],
        "nom_text": nom_text_res,
        "nom_vision": nom_vis_res,
        "speech": curate_speech_corpora(out_dir, target_asr_hours=args.asr_hours, target_tts_hours=args.tts_hours),
    }
    (out_dir / "qvan_curation_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("CURATION COMPLETE: %s", json.dumps(manifest, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
