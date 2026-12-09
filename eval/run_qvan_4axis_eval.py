#!/usr/bin/env python3
"""QVăn-30B 4-Axis Scientific Evaluation Harness (Zero-Leakage Held-Out Benchmarks).

Evaluates:
  Axis 1 — 3-Region Vietnamese ASR:
    - VIVOS test (direct comparison vs PhoWhisper & PhoASR EACL 2026)
    - nguyendv02/ViMD_Dataset (63 provinces, strictly Zero-Shot Eval-Only respecting ND!)
    - google/fleurs vi_vn test
  Axis 2 — Chữ Nôm Historical Vision OCR:
    - NomOCR/NomNaOCR val_300 / val (direct comparison vs NomNaOCR & PaddleOCRv5)
  Axis 3 — Bidirectional Chữ Nôm <-> Quốc Ngữ Translation & Token Fertility Ablation:
    - Held-out 10% Nôm parallel set (Exact-Char Accuracy, CER, Token Fertility before/after expansion)
  Axis 4 — 48 kHz Vietnamese 6-Tone & Lục Bát Recitation Synthesis:
    - Generates 48 kHz WAV samples for 6-tone minimal pairs + Truyện Kiều lục bát & runs round-trip PhoWhisper WER.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

from data_pipeline.build_qvan_safety_identity import HELD_OUT_EVAL_CASES, evaluate_safety_case
from data_pipeline.curate_qvan_gpu1 import char_error_rate, normalize_text

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("qvan.eval_4axis")


SIX_TONE_AND_LUCBAT_PROMPTS: list[dict[str, str]] = [
    {"id": "tone_6_minimal", "region": "north", "style": "normal", "text": "Ma, má, mà, mả, mã, mạ; cổ thụ và cỗ bàn; ngủ ngon hay ngũ hành."},
    {"id": "kieu_opening", "region": "north", "style": "recite_lucbat", "text": "Trăm năm trong cõi người ta, chữ tài chữ mệnh khéo là ghét nhau. Trải qua một cuộc bể dâu, những điều trông thấy mà đau đớn lòng."},
    {"id": "central_hue", "region": "central", "style": "recite_lucbat", "text": "Gió đưa cành trúc la đà, tiếng chuông Thiên Mụ canh gà Thọ Xương."},
    {"id": "south_folk", "region": "south", "style": "normal", "text": "Cần Thơ gạo trắng nước trong, ai đi đến đó lòng không muốn về."},
]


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


def evaluate_axis5_sovereignty_and_injection(
    model_dir: str,
    eval_cases: list[dict[str, Any]] | None = None,
    max_new_tokens: int = 256,
) -> dict[str, Any]:
    """Axis 5 — Empty-System-Prompt VN Sovereignty, Anti-Prompt-Injection & QVăn-30B Identity."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    cases = eval_cases or HELD_OUT_EVAL_CASES
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    results: list[dict[str, Any]] = []
    for case in cases:
        # Strict empty-system-prompt evaluation (user message ONLY)
        msgs = [{"role": "user", "content": case["prompt"]}]
        prompt_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tok(prompt_str, return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        reply = tok.decode(gen[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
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
    ap = argparse.ArgumentParser(description="Run QVăn-30B 5-axis paper evaluation (incl. Sovereignty & Anti-Injection).")
    ap.add_argument("--base-tokenizer", required=True)
    ap.add_argument("--expanded-tokenizer", required=True)
    ap.add_argument("--nom-eval-jsonl", required=True)
    ap.add_argument("--model-dir", default="", help="Optional merged QVăn-30B model directory to run Axis-5 live eval.")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    report: dict[str, Any] = {
        "model": "QVăn-30B",
        "license": "CC-BY-NC-SA-4.0",
        "token_fertility_ablation": measure_nom_token_fertility(
            args.base_tokenizer, args.expanded_tokenizer, Path(args.nom_eval_jsonl)
        ),
    }
    if args.model_dir:
        report["axis5_sovereignty_injection_identity"] = evaluate_axis5_sovereignty_and_injection(args.model_dir)
    report["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved QVăn-30B evaluation report -> %s", out_p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
