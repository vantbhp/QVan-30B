#!/usr/bin/env python3
"""Append clean `Aerbote88/nom-ocr-data` (`lines` config) woodblock OCR images into `nom_vision_train.jsonl`.

Enforces:
  - Strict dHash zero-leakage against `nom_vision_val.jsonl`
  - Strict PRC-Simplified-only filter (`detect_simplified_only_cjk`)
  - Exact Unicode NFC normalization
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from datasets import load_dataset
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.prepare_clean_data import (
    detect_simplified_only_cjk,
    image_dhash,
    normalize_text,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("qvan.topup_aerbote")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/opt/dlami/nvme/qvan_clean_data")
    ap.add_argument("--cap", type=int, default=12000)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    img_dir = data_dir / "nom_images"
    img_dir.mkdir(parents=True, exist_ok=True)

    val_path = data_dir / "nom_vision_val.jsonl"
    train_path = data_dir / "nom_vision_train.jsonl"

    val_hashes: set[str] = set()
    if val_path.is_file():
        for ln in val_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("dhash"):
                val_hashes.add(r["dhash"])

    existing_ids: set[str] = set()
    if train_path.is_file():
        for ln in train_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("id"):
                existing_ids.add(r["id"])

    logger.info("Loaded %d val dHashes and %d existing train vision rows.", len(val_hashes), len(existing_ids))
    ds = load_dataset("Aerbote88/nom-ocr-data", "lines", split="train", streaming=True)

    added = 0
    blocked_dhash = 0
    dropped_simp = 0
    new_rows: list[dict[str, str]] = []

    for idx, ex in enumerate(ds):
        if added >= args.cap:
            break
        rec_id = f"aerbote_lines_{idx:06d}"
        if rec_id in existing_ids:
            continue
        img = ex.get("image")
        txt = normalize_text(ex.get("text") or ex.get("label") or ex.get("transcription") or "")
        if img is None or len(txt) < 2:
            continue
        if detect_simplified_only_cjk(txt):
            dropped_simp += 1
            continue
        if not isinstance(img, Image.Image):
            img = Image.open(img)
        img = img.convert("RGB")
        dh = image_dhash(img)
        if dh in val_hashes:
            blocked_dhash += 1
            continue
        p = img_dir / f"{rec_id}.png"
        if not p.is_file():
            img.save(p, format="PNG")
        new_rows.append(
            {
                "id": rec_id,
                "source": "Aerbote88/nom-ocr-data:lines",
                "license": "cc-by-4.0",
                "image_path": str(p),
                "nom_text": txt,
            }
        )
        added += 1

    if new_rows:
        with train_path.open("a", encoding="utf-8") as wf:
            for r in new_rows:
                wf.write(json.dumps(r, ensure_ascii=False) + "\n")

    logger.info(
        "DONE Aerbote88/nom-ocr-data:lines top-up: added=%d blocked_dhash=%d dropped_simp=%d",
        added,
        blocked_dhash,
        dropped_simp,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
