#!/usr/bin/env python3
"""Parallel Synthetic Chữ Nôm Woodblock & Manuscript Page Generator (Vertical RTL + Horizontal LTR).

Targets rare CJK Extension A-F Chữ Nôm characters using the MIT-licensed NomNaTong font (or any
supplied CJK Ext B-F font) with authentic historical paper texture, column borders, subtle ink
bleed, and mild geometric skew so Qwen3.8-27B's Native Vision Encoder sees every expanded token.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def render_nom_woodblock_image(
    text: str,
    font_path: str | Path | None = None,
    vertical_rtl: bool = True,
    font_size: int = 44,
    seed: int = 42,
) -> Image.Image:
    """Render a realistic historical paper / woodblock page of Chữ Nôm text."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    chars = [c for c in text.strip() if not c.isspace()]
    if not chars:
        chars = ["𡨸", "喃"]

    if font_path and Path(font_path).is_file():
        font = ImageFont.truetype(str(font_path), font_size)
    else:
        font = ImageFont.load_default()

    pad = 40
    if vertical_rtl:
        max_rows = rng.randint(6, 10)
        n_cols = max(1, math.ceil(len(chars) / max_rows))
        col_w = int(font_size * 1.38)
        row_h = int(font_size * 1.24)
        width = pad * 2 + n_cols * col_w + 16
        height = pad * 2 + min(len(chars), max_rows) * row_h + 16
    else:
        max_cols = rng.randint(8, 14)
        n_rows = max(1, math.ceil(len(chars) / max_cols))
        col_w = int(font_size * 1.18)
        row_h = int(font_size * 1.38)
        width = pad * 2 + min(len(chars), max_cols) * col_w + 16
        height = pad * 2 + n_rows * row_h + 16

    # Aged giấy dó (mulberry paper) warm background with subtle fiber grain
    base_rgb = np.array([rng.randint(226, 244), rng.randint(212, 232), rng.randint(178, 204)], dtype=np.float32)
    noise = np_rng.normal(0.0, 5.5, size=(height, width, 3)).astype(np.float32)
    arr = np.clip(base_rgb[None, None, :] + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Woodblock double border (khung mộc bản cổ)
    ink_level = rng.randint(18, 48)
    ink_color = (ink_level, ink_level, ink_level + rng.randint(0, 8))
    if rng.random() < 0.85:
        draw.rectangle([14, 14, width - 15, height - 15], outline=ink_color, width=3)
        draw.rectangle([22, 22, width - 23, height - 23], outline=ink_color, width=1)

    if vertical_rtl:
        # Traditional Sino-Nôm woodblock: columns from RIGHT to LEFT, characters TOP to BOTTOM
        for idx, ch in enumerate(chars):
            col_idx = idx // max_rows
            row_idx = idx % max_rows
            x = width - pad - (col_idx + 1) * col_w + rng.randint(-2, 2)
            y = pad + row_idx * row_h + rng.randint(-2, 2)
            draw.text((x, y), ch, fill=ink_color, font=font)
            if row_idx == 0 and col_idx > 0 and rng.random() < 0.7:
                line_x = width - pad - col_idx * col_w
                draw.line([(line_x, 24), (line_x, height - 24)], fill=ink_color, width=1)
    else:
        for idx, ch in enumerate(chars):
            row_idx = idx // max_cols
            col_idx = idx % max_cols
            x = pad + col_idx * col_w + rng.randint(-2, 2)
            y = pad + row_idx * row_h + rng.randint(-2, 2)
            draw.text((x, y), ch, fill=ink_color, font=font)

    # Subtle historical ink bleed / blur + gentle scan rotation
    if rng.random() < 0.45:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.8)))
    angle = rng.uniform(-1.8, 1.8)
    if abs(angle) > 0.2:
        img = img.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=tuple(int(c) for c in base_rgb))
    return img


def _render_worker(task: tuple[int, str, str, str, str, bool]) -> dict[str, Any]:
    idx, nom_text, quoc_ngu, font_path, out_dir, vertical_rtl = task
    img = render_nom_woodblock_image(
        nom_text,
        font_path=font_path or None,
        vertical_rtl=vertical_rtl,
        font_size=40 + (idx % 12),
        seed=20261210 + idx,
    )
    fname = f"synth_nom_{idx:06d}.png"
    out_path = Path(out_dir) / fname
    img.save(out_path, format="PNG", optimize=True)
    tag = "<|nom_ocr_vertical|>" if vertical_rtl else "<|nom_ocr_horizontal|>"
    prompt = (
        f"{tag} Hãy đọc chính xác chữ Nôm trong ảnh mộc bản sau (theo cột dọc từ phải sang trái) "
        f"và phiên âm sang chữ Quốc ngữ."
        if vertical_rtl
        else f"{tag} Hãy đọc chính xác dòng chữ Nôm trong ảnh sau và phiên âm sang chữ Quốc ngữ."
    )
    return {
        "id": f"qvan_synth_nom_{idx:06d}",
        "task": "nom_ocr_synth",
        "license": "MIT",
        "image_path": str(out_path),
        "vertical_rtl": vertical_rtl,
        "nom_text": nom_text,
        "quoc_ngu": quoc_ngu,
        "prompt": prompt,
        "response": f"<|nom_script|>{nom_text}\n<|quoc_ngu|>{quoc_ngu}",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate parallel synthetic Chữ Nôm woodblock/printed OCR pages.")
    ap.add_argument("--pairs-jsonl", required=True, help="JSONL with {nom_text, quoc_ngu} pairs")
    ap.add_argument("--font-path", default="", help="Single TTF font path OR directory containing multiple TTF fonts (NomNaTong, Minh-Nguyen, Gothic-Nguyen)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--max-samples", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    font_paths: list[str] = []
    if args.font_path:
        fp = Path(args.font_path)
        if fp.is_dir():
            font_paths = sorted(str(p) for p in fp.glob("*.ttf") if p.stat().st_size > 100_000)
        elif fp.is_file():
            font_paths = [str(fp)]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks: list[tuple[int, str, str, str, str, bool]] = []
    with Path(args.pairs_jsonl).open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if len(tasks) >= args.max_samples:
                break
            obj = json.loads(line)
            nom = str(obj.get("nom_text", "")).strip()
            qn = str(obj.get("quoc_ngu", "")).strip()
            if not nom or not qn or len(nom) > 80:
                continue
            vertical = (i % 5) != 0  # 80% traditional vertical RTL woodblocks, 20% horizontal
            chosen_font = font_paths[len(tasks) % len(font_paths)] if font_paths else ""
            tasks.append((len(tasks), nom, qn, chosen_font, str(out_dir), vertical))

    out_jsonl = Path(args.out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool, out_jsonl.open("w", encoding="utf-8") as wf:
        for rec in pool.map(_render_worker, tasks, chunksize=64):
            wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Generated {len(tasks)} synthetic woodblock Nôm OCR pages -> {out_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
