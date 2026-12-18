#!/usr/bin/env python3
"""Chữ Nôm CJK Extension A-F Vocabulary Expansion with Phonetic-Semantic Mean Initialization.

Empirical audit of `Qwen/Qwen3.8-27B/vocab.json` (248,044 entries, config vocab_size=248,320):
  - CJK BMP (U+4E00-U+9FFF): 5,425 single-char tokens
  - CJK Ext A (U+3400-U+4DBF): 0 single-char tokens
  - CJK Ext B (U+20000-U+2A6DF): 0 single-char tokens
  - CJK Ext C-F (U+2A700-U+2EE5F): 0 single-char tokens
  - 15/16 core Chữ Nôm glyphs shatter into 4 UTF-8 byte tokens.

This module expands the tokenizer and embedding / lm_head matrices cleanly to a TensorCore-aligned
target size (`260,096`), initializing each new Chữ Nôm embedding via:
    e_nom = 0.6 * mean(embed(Quốc Ngữ reading)) + 0.4 * mean(embed(component/BMP glyphs))
and registers a selective gradient-mask hook for Stage 1 so the original 248,320 pretrained rows
remain untouched while new Chữ Nôm & control tokens warm up cleanly.
"""

from __future__ import annotations

import json
import logging
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import torch

logger = logging.getLogger("qvan.vocab_expansion")

QVAN_TARGET_VOCAB_SIZE = 260096  # Multiple of 256 for Hopper TensorCores

CONTROL_TOKENS: list[str] = [
    "<|audio_start|>",
    "<|audio_end|>",
    "<|speech_start|>",
    "<|speech_end|>",
    "<|nom_ocr_vertical|>",
    "<|nom_ocr_horizontal|>",
    "<|nom_script|>",
    "<|quoc_ngu|>",
    "<|region_north|>",
    "<|region_central|>",
    "<|region_south|>",
    "<|style_normal|>",
    "<|style_recite_lucbat|>",
    "<|style_recite_stlb|>",
    "<|style_lecture|>",
    "<|tone_strict|>",
    "<|emotion_neutral|>",
    "<|emotion_solemn|>",
    "<|emotion_lyrical|>",
    "<|emotion_dramatic|>",
    "<|emotion_gentle|>",
]

# Core canonical Vietnamese Chữ Nôm characters guaranteed to be included even before corpus scanning
SEED_CORE_NOM_READINGS: dict[str, tuple[str, str]] = {
    "𡨸": ("chữ", "字"),
    "𠬠": ("một", "沒"),
    "𠊛": ("người", "人"),
    "𤾓": ("trăm", "百"),
    "𡗶": ("trời", "天"),
    "𣎃": ("tháng", "月"),
    "𠄩": ("hai", "二"),
    "𠀧": ("ba", "三"),
    "𦊚": ("bốn", "四"),
    "𠄼": ("năm", "五"),
    "𠇍": ("mấy", "幾"),
    "𠫾": ("đi", "多"),
    "𠓨": ("vào", "入"),
    "𡔖": ("đất", "土"),
    "𣅶": ("lúc", "日"),
    "𢚸": ("lòng", "心"),
    "𣈜": ("ngày", "日"),
    "𡄎": ("nói", "口"),
    "𧵆": ("bạc", "貝"),
    "𣘃": ("cây", "木"),
    "𤅶": ("bến", "水"),
    "𡶀": ("núi", "山"),
    "𢬣": ("tay", "手"),
    "𥋏": ("mắt", "目"),
    "𦖻": ("nghe", "耳"),
    "𨑮": ("mười", "十"),
    "𠳨": ("hỏi", "口"),
    "𠸜": ("tên", "名"),
    "𢝙": ("vui", "心"),
    "𢞂": ("buồn", "心"),
    "𣾼": ("trong", "水"),
    "𤄯": ("nước", "水"),
}


def is_cjk_ext_or_rare_nom(ch: str) -> bool:
    """Return True if single character lies in CJK Ext A-F or CJK Compatibility/Ideograph blocks."""
    if len(ch) != 1:
        return False
    cp = ord(ch)
    return (
        (0x3400 <= cp <= 0x4DBF)       # CJK Ext A
        or (0x4E00 <= cp <= 0x9FFF)    # CJK BMP (filtered later against base tokenizer)
        or (0xF900 <= cp <= 0xFAFF)    # CJK Compatibility Ideographs
        or (0x20000 <= cp <= 0x2A6DF)  # CJK Ext B
        or (0x2A700 <= cp <= 0x2B73F)  # CJK Ext C
        or (0x2B740 <= cp <= 0x2B81F)  # CJK Ext D
        or (0x2B820 <= cp <= 0x2CEAF)  # CJK Ext E
        or (0x2CEB0 <= cp <= 0x2EBEF)  # CJK Ext F
        or (0x2F800 <= cp <= 0x2FA1F)  # CJK Compatibility Supplement
    )


def _is_single_token_in_tokenizer(tokenizer: Any, ch: str) -> bool:
    ids = tokenizer.encode(ch, add_special_tokens=False)
    return len(ids) == 1


def collect_nom_ext_characters(
    texts: Iterable[str],
    tokenizer: Any,
    max_new_nom_tokens: int = 6144,
    min_freq: int = 1,
) -> list[str]:
    """Scan Chữ Nôm texts and select up to `max_new_nom_tokens` missing single-char glyphs."""
    counts: Counter[str] = Counter()
    for ch in SEED_CORE_NOM_READINGS:
        counts[ch] += max(min_freq, 1000)

    for text in texts:
        norm = unicodedata.normalize("NFC", text)
        for ch in norm:
            if is_cjk_ext_or_rare_nom(ch):
                counts[ch] += 1

    selected: list[str] = []
    for ch, freq in counts.most_common():
        if freq < min_freq:
            continue
        if _is_single_token_in_tokenizer(tokenizer, ch):
            continue
        selected.append(ch)
        if len(selected) >= max_new_nom_tokens:
            break
    return selected


def _mean_token_embed(
    tokenizer: Any,
    embed_weight: torch.Tensor,
    text: str,
    orig_vocab_size: int,
) -> torch.Tensor | None:
    if not text:
        return None
    ids = [tid for tid in tokenizer.encode(text, add_special_tokens=False) if 0 <= tid < orig_vocab_size]
    if not ids:
        return None
    idx_t = torch.tensor(ids, dtype=torch.long, device=embed_weight.device)
    return embed_weight.index_select(0, idx_t).float().mean(dim=0)


def expand_tokenizer_and_embeddings(
    tokenizer: Any,
    model: torch.nn.Module,
    new_nom_chars: list[str],
    nom_readings: dict[str, tuple[str, str]] | None = None,
    control_tokens: list[str] | None = None,
    pad_to_multiple_of: int = 256,
    target_vocab_size: int | None = None,
) -> dict[str, Any]:
    """Add Chữ Nôm + control tokens and initialize new rows via Phonetic-Semantic Mean Init."""
    readings = dict(SEED_CORE_NOM_READINGS)
    if nom_readings:
        readings.update(nom_readings)

    orig_len = len(tokenizer)
    input_emb = model.get_input_embeddings()
    orig_vocab_rows = int(input_emb.weight.shape[0])

    base_vocab = tokenizer.get_vocab()
    specials = [t for t in (control_tokens if control_tokens is not None else CONTROL_TOKENS) if t not in base_vocab]
    nom_to_add = [c for c in new_nom_chars if c not in base_vocab]

    # Capture base-tokenizer mean vectors BEFORE adding new tokens (so fallback encode uses old vocab)
    in_w = input_emb.weight.detach()
    out_emb = model.get_output_embeddings()
    out_w = out_emb.weight.detach() if (out_emb is not None and out_emb.weight is not input_emb.weight) else None

    global_mean_in = in_w[:orig_vocab_rows].float().mean(dim=0)
    global_mean_out = out_w[:orig_vocab_rows].float().mean(dim=0) if out_w is not None else None

    init_in_map: dict[str, torch.Tensor] = {}
    init_out_map: dict[str, torch.Tensor] = {}
    phonetic_hits = 0

    for ch in nom_to_add:
        qn, comp = readings.get(ch, ("", ""))
        v_qn_in = _mean_token_embed(tokenizer, in_w, qn, orig_vocab_rows)
        v_cp_in = _mean_token_embed(tokenizer, in_w, comp, orig_vocab_rows)
        if v_qn_in is not None and v_cp_in is not None:
            vec_in = 0.6 * v_qn_in + 0.4 * v_cp_in
            phonetic_hits += 1
        elif v_qn_in is not None:
            vec_in = v_qn_in
            phonetic_hits += 1
        elif v_cp_in is not None:
            vec_in = v_cp_in
        else:
            v_utf8 = _mean_token_embed(tokenizer, in_w, ch, orig_vocab_rows)
            vec_in = v_utf8 if v_utf8 is not None else global_mean_in
        init_in_map[ch] = vec_in

        if out_w is not None:
            v_qn_out = _mean_token_embed(tokenizer, out_w, qn, orig_vocab_rows)
            v_cp_out = _mean_token_embed(tokenizer, out_w, comp, orig_vocab_rows)
            if v_qn_out is not None and v_cp_out is not None:
                vec_out = 0.6 * v_qn_out + 0.4 * v_cp_out
            elif v_qn_out is not None:
                vec_out = v_qn_out
            elif v_cp_out is not None:
                vec_out = v_cp_out
            else:
                v_utf8_o = _mean_token_embed(tokenizer, out_w, ch, orig_vocab_rows)
                vec_out = v_utf8_o if v_utf8_o is not None else global_mean_out
            assert vec_out is not None
            init_out_map[ch] = vec_out

    n_special = tokenizer.add_special_tokens({"additional_special_tokens": specials}) if specials else 0
    n_nom = tokenizer.add_tokens(nom_to_add) if nom_to_add else 0

    def _lookup_tid(tok_str: str) -> int | None:
        if hasattr(tokenizer, "convert_tokens_to_ids"):
            tid = tokenizer.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0:
                return tid
        vm = tokenizer.get_vocab()
        if tok_str in vm:
            return int(vm[tok_str])
        enc = tokenizer.encode(tok_str, add_special_tokens=False)
        return int(enc[0]) if len(enc) == 1 else None

    assigned_nom_ids: dict[str, int] = {}
    for ch in init_in_map:
        tid = _lookup_tid(ch)
        if tid is not None:
            assigned_nom_ids[ch] = tid
    assigned_sp_ids: dict[str, int] = {}
    for sp in specials:
        tid = _lookup_tid(sp)
        if tid is not None:
            assigned_sp_ids[sp] = tid

    max_assigned = max(
        [len(tokenizer) - 1, orig_len - 1]
        + list(assigned_nom_ids.values())
        + list(assigned_sp_ids.values())
    )
    new_len = max(len(tokenizer), max_assigned + 1)
    final_rows = target_vocab_size if (target_vocab_size is not None and target_vocab_size >= new_len) else new_len
    if pad_to_multiple_of > 1 and final_rows % pad_to_multiple_of != 0:
        final_rows = ((final_rows + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of

    try:
        model.resize_token_embeddings(final_rows, mean_resizing=False)
    except TypeError:
        model.resize_token_embeddings(final_rows)

    with torch.no_grad():
        new_in_w = model.get_input_embeddings().weight
        new_out_emb = model.get_output_embeddings()
        new_out_w = (
            new_out_emb.weight
            if (new_out_emb is not None and new_out_emb.weight is not new_in_w)
            else None
        )
        for ch, tid in assigned_nom_ids.items():
            vec = init_in_map[ch]
            new_in_w[tid].copy_(vec.to(dtype=new_in_w.dtype, device=new_in_w.device))
            if new_out_w is not None and ch in init_out_map:
                new_out_w[tid].copy_(init_out_map[ch].to(dtype=new_out_w.dtype, device=new_out_w.device))
        for sp, tid in assigned_sp_ids.items():
            new_in_w[tid].copy_(global_mean_in.to(dtype=new_in_w.dtype, device=new_in_w.device))
            if new_out_w is not None and global_mean_out is not None:
                new_out_w[tid].copy_(global_mean_out.to(dtype=new_out_w.dtype, device=new_out_w.device))

    report = {
        "orig_tokenizer_len": orig_len,
        "orig_embedding_rows": orig_vocab_rows,
        "added_special_tokens": int(n_special),
        "added_nom_tokens": int(n_nom),
        "phonetic_semantic_initialized": int(phonetic_hits),
        "new_tokenizer_len": new_len,
        "final_embedding_rows": int(final_rows),
        "trainable_row_start": int(orig_len),
        "trainable_row_end": int(new_len),
    }
    logger.info("Expanded QVăn vocab: %s", json.dumps(report, ensure_ascii=False))
    return report


def register_frozen_vocab_grad_mask(
    model: torch.nn.Module,
    freeze_before_idx: int,
) -> list[Any]:
    """Zero gradients on original pretrained rows `[0 : freeze_before_idx]` during Stage 1 warmup."""
    handles: list[Any] = []
    seen_ids: set[int] = set()

    for emb in (model.get_input_embeddings(), model.get_output_embeddings()):
        if emb is None or not hasattr(emb, "weight"):
            continue
        w = emb.weight
        if id(w) in seen_ids:
            continue
        seen_ids.add(id(w))
        w.requires_grad_(True)

        def _mask_hook(grad: torch.Tensor, cut: int = freeze_before_idx) -> torch.Tensor:
            if grad is None or cut <= 0:
                return grad
            grad[:cut].zero_()
            return grad

        handles.append(w.register_hook(_mask_hook))

    logger.info("Registered frozen-vocab gradient mask on %d embedding matrix(es) for rows [0:%d].", len(handles), freeze_before_idx)
    return handles


def patch_qwen4_tokenizer_decode(save_dir: Path) -> bool:
    """Patch `tokenization_qwen4.py` inside `save_dir` so added Chữ Nôm tokens decode losslessly without KeyError."""
    tok_py = save_dir / "tokenization_qwen4.py"
    if not tok_py.is_file():
        return False
    src = tok_py.read_text(encoding="utf-8")
    src_norm = src.replace("\r\n", "\n")
    changed = False

    old_conv = (
        '    def convert_tokens_to_string(self, tokens: list[str]) -> str:\n'
        '        text = "".join(tokens)\n'
        '        return bytearray(self.byte_decoder[character] for character in text).decode("utf-8", "replace")'
    )
    new_conv = (
        '    def convert_tokens_to_string(self, tokens: list[str]) -> str:\n'
        '        out_parts: list[str] = []\n'
        '        byte_buf = bytearray()\n'
        '        bd = self.byte_decoder\n'
        '        for tok in tokens:\n'
        '            if tok and all(ch in bd for ch in tok):\n'
        '                byte_buf.extend(bd[ch] for ch in tok)\n'
        '            else:\n'
        '                if byte_buf:\n'
        '                    out_parts.append(byte_buf.decode("utf-8", "replace"))\n'
        '                    byte_buf.clear()\n'
        '                out_parts.append(tok)\n'
        '        if byte_buf:\n'
        '            out_parts.append(byte_buf.decode("utf-8", "replace"))\n'
        '        return "".join(out_parts)'
    )
    if old_conv in src_norm:
        src_norm = src_norm.replace(old_conv, new_conv, 1)
        changed = True

    old_dec = (
        '    def decode(self, token_ids: int | list[int], **kwargs) -> str:\n'
        '        if kwargs:\n'
        '            return super().decode(token_ids, **kwargs)\n'
        '        values = [token_ids] if isinstance(token_ids, int) else token_ids\n'
        '        return self.model.decode(cast(list[int], values))'
    )
    new_dec = (
        '    def decode(self, token_ids: int | list[int], **kwargs) -> str:\n'
        '        if kwargs or getattr(self, "_added_tokens_decoder", None):\n'
        '            return super().decode(token_ids, **kwargs)\n'
        '        values = [token_ids] if isinstance(token_ids, int) else token_ids\n'
        '        return self.model.decode(cast(list[int], values))'
    )
    if old_dec in src_norm:
        src_norm = src_norm.replace(old_dec, new_dec, 1)
        changed = True

    if changed:
        tok_py.write_text(src_norm, encoding="utf-8")
        logger.info("Patched Qwen4Tokenizer for lossless Chữ Nôm decode -> %s", tok_py)
    return changed


def save_vocab_expansion_manifest(path: Path, report: dict[str, Any], new_nom_chars: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "report": report,
        "num_nom_chars": len(new_nom_chars),
        "sample_nom_chars": new_nom_chars[:64],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
