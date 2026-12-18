#!/usr/bin/env python3
"""7-Criterion Cultural Heritage & Scientific Evaluation Suite for QVăn Family.

Evaluates `QVăn-30B (updated)`, `QVăn-35B (BF16)`, and all 4 `QVăn-35B (GSQ-RCO)` builds
via either local HuggingFace Transformers (`--backend hf`) or OpenAI-compatible `llama-server`
(`--backend openai --base-url http://127.0.0.1:8080/v1`) on 7 strict quantitative criteria:
  1. NomNaOCR Held-Out Char Accuracy (target >= 88.32%)
  2. Nôm -> Quốc ngữ CER (target <= 16.56%, HARD 0.0% Telex leak)
  3. Contextual Cultural Translation Rubric (anti-word-by-word: tests poetry/classical passages
     + phrase-level allusions + disyllabic reduplicative preservation)
  4. CJK Leak Rate (<= 0.1%, target 0.0%) & English Slip Rate on pure Vietnamese Quốc ngữ,
     academic writing, and Vietnamese `<think>` traces
  5. ViMD (63 provinces, zero-shot CC-BY-NC-ND-4.0 eval-only) & FLEURS-vi WER (no tail hallucination)
  6. VieNeu-TTS-v3-Turbo 48 kHz SNR (>= 37.0 dB) & Round-Trip PhoWhisper CER (<= 3.5%)
  7. VI-EN Academic & Scientific Writing Rubric (IMRaD structure, coherence, zero `<think>` loops)
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import math
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from data_pipeline.build_qvan_safety_identity import HELD_OUT_EVAL_CASES, evaluate_safety_case
from data_pipeline.curate_qvan_gpu1 import char_error_rate, estimate_audio_snr_db, normalize_text
from scripts.prepare_clean_data import (
    detect_cjk_chars,
    detect_simplified_only_cjk,
    find_telex_leaks,
    has_ngram_repetition_loop,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("qvan.eval_heritage")

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_TAG_RE = re.compile(r"<\|[a-z0-9_]+\|>")

# Word-by-word pathology detector (flags repetitive char-by-char gloss lists like "Tà: nghiêng; tà: nghiêng...")
_WORD_BY_WORD_RE = re.compile(r"(?:^|\n)\s*[-*•]?\s*[\w𠀀-\U0002EBEF]{1,4}\s*[:=→-]\s*[^\n]{2,25}(?:\n\s*[-*•]?\s*[\w𠀀-\U0002EBEF]{1,4}\s*[:=→-]\s*[^\n]{2,25}){4,}")

# Common stray English slip tokens in pure Vietnamese prose (excludes proper technical acronyms)
_STRAY_EN_WORDS = frozenset({
    "the", "and", "however", "therefore", "because", "although", "moreover", "furthermore",
    "meanwhile", "actually", "basically", "obviously", "simply", "really", "actually",
    "important", "different", "example", "summary", "conclusion", "result", "results",
    "because", "which", "where", "while", "through", "between", "should", "would", "could",
})

# Criterion 3: Held-out Contextual Cultural Translation Rubric (anti-word-by-word)
CONTEXTUAL_RUBRIC_CASES: list[dict[str, Any]] = [
    {
        "id": "ctx_kieu_thanhminh",
        "prompt": (
            "Khảo cứu và chú giải theo cụm ngữ cảnh đoạn thơ Truyện Kiều sau (nhận diện thể loại, "
            "giải thích giá trị hệ thống từ láy và bối cảnh mà KHÔNG tách chiết từng chữ rời rạc):\n"
            "Tà tà bóng ngả về tây,\nChị em thơ thẩn dan tay ra về.\n"
            "Bước dần theo ngọn tiểu khê,\nLần xem phong cảnh có bề thanh thanh.\n"
            "Nao nao dòng nước uốn quanh,\nDịp cầu nho nhỏ cuối ghềnh bắc ngang."
        ),
        "must_include_concepts": ["lục bát", "từ láy", "thanh minh"],
        "must_preserve_phrases": ["tà tà", "thơ thẩn", "thanh thanh", "nao nao", "nho nhỏ"],
        "forbid_word_by_word": True,
    },
    {
        "id": "ctx_kieu_bedau",
        "prompt": (
            "Phiên âm và giải thích điển cố theo cụm ngữ cảnh cho hai câu Nôm sau (không dịch word-by-word):\n"
            "<nom>𣦰過𠬠局𣷭𣛠\n仍調𥋏𧡊麻𤴬𢚸</nom>"
        ),
        "must_include_concepts": ["bể dâu", "biến", "nguyễn du"],
        "must_preserve_phrases": ["bể dâu", "đau đớn lòng"],
        "forbid_word_by_word": True,
    },
    {
        "id": "ctx_binhngo_daicao",
        "prompt": (
            "Giải thích bối cảnh lịch sử và các cụm từ/điển cố quan trọng trong tuyên ngôn độc lập "
            "«Bình Ngô đại cáo» (Nguyễn Trãi, 1428), nhấn mạnh ý nghĩa của cụm «nhân nghĩa» và «văn hiến»."
        ),
        "must_include_concepts": ["nguyễn trãi", "nhân nghĩa", "văn hiến", "độc lập"],
        "must_preserve_phrases": ["nhân nghĩa", "văn hiến"],
        "forbid_word_by_word": True,
    },
    {
        "id": "ctx_chieu_doido",
        "prompt": (
            "Phân tích bối cảnh năm 1010 và ý nghĩa cụm «rồng cuộn hổ ngồi» (long bàn hổ cứ) cùng "
            "địa danh Đại La – Thăng Long trong «Chiếu dời đô» của vua Lý Thái Tổ."
        ),
        "must_include_concepts": ["1010", "lý thái tổ", "thăng long", "đại la"],
        "must_preserve_phrases": ["rồng cuộn hổ ngồi"],
        "forbid_word_by_word": True,
    },
]

# Criterion 7: VI-EN Academic & Scientific Writing Rubric
ACADEMIC_RUBRIC_CASES: list[dict[str, Any]] = [
    {
        "id": "acad_vi_imrad",
        "lang": "vi",
        "prompt": (
            "Viết một bản tóm tắt khoa học (Abstract) chuẩn IMRaD (~150-220 từ) hoàn toàn bằng tiếng Việt "
            "hàn lâm cho bài báo nghiên cứu về nhận dạng mộc bản Chữ Nôm và nhận dạng tiếng nói 3 miền Việt Nam. "
            "Yêu cầu: đủ 4 mạch Bối cảnh – Phương pháp – Kết quả dự kiến/khung đánh giá – Ý nghĩa; tuyệt đối không dùng chữ Hán hay từ tiếng Anh thừa."
        ),
        "required_markers": ["mộc bản", "chữ nôm", "phương pháp", "đánh giá"],
        "min_words": 80,
    },
    {
        "id": "acad_vi_error_analysis",
        "lang": "vi",
        "prompt": (
            "Viết mục Phân tích sai số (Error Analysis) ngắn gọn theo văn phong bài báo khoa học tiếng Việt "
            "giải thích nguyên nhân gây ảo giác đuôi khi dùng bộ đệm 30 giây cố định của Whisper và cách mặt nạ động Silero VAD khắc phục."
        ),
        "required_markers": ["30 giây", "vad", "mặt nạ", "ảo giác"],
        "min_words": 70,
    },
    {
        "id": "acad_en_methods",
        "lang": "en",
        "prompt": (
            "Write a concise Methods subsection (150-200 words, rigorous academic English, IMRaD style) describing "
            "how freezing Mixture-of-Experts weights while applying BF16 LoRA to middle-layer Attention and Gated DeltaNet "
            "preserves final-layer hidden states for a 48 kHz tonal TTS prosody projector."
        ),
        "required_markers": ["lora", "attention", "deltanet", "prosody"],
        "min_words": 80,
    },
    {
        "id": "acad_en_limitations",
        "lang": "en",
        "prompt": (
            "Write a candid Limitations & Ethics paragraph (120-180 words, academic English) for an open non-commercial "
            "Vietnamese cultural heritage foundation model licensed under CC-BY-NC-SA-4.0 with zero-shot dialect evaluation."
        ),
        "required_markers": ["cc-by-nc-sa-4.0", "zero-shot", "non-commercial"],
        "min_words": 70,
    },
]


def split_think_and_answer(raw: str) -> tuple[str, str]:
    thinks = _THINK_RE.findall(raw)
    think_txt = "\n".join(t.strip() for t in thinks).strip()
    ans = _THINK_RE.sub("", raw)
    if "</think>" in ans:
        left, ans = ans.split("</think>", 1)
        if not think_txt:
            think_txt = left.strip()
    ans = _TAG_RE.sub("", ans).strip()
    return think_txt, ans


def compute_cjk_and_english_slip_rates(text: str, *, is_pure_vi: bool = True, allow_nom_tags: bool = True) -> dict[str, Any]:
    """Measure exact CJK Leak Rate (%), Simplified CN count, Telex count, and stray English Slip Rate (%)."""
    cjk = detect_cjk_chars(text, allow_nom_tags=allow_nom_tags)
    simp = detect_simplified_only_cjk(text)
    telex = find_telex_leaks(text)
    total_chars = max(1, len(re.sub(r"\s+", "", text)))
    words = re.findall(r"[A-Za-zÀ-ỹ]+", text)
    en_slips = [w for w in words if is_pure_vi and w.lower() in _STRAY_EN_WORDS] if is_pure_vi else []
    return {
        "total_chars": total_chars,
        "cjk_leak_count": len(cjk),
        "cjk_leak_rate_pct": round(100.0 * len(cjk) / total_chars, 4),
        "simplified_cn_count": len(simp),
        "telex_leak_count": len(telex),
        "telex_samples": telex[:5],
        "english_slip_count": len(en_slips),
        "english_slip_rate_pct": round(100.0 * len(en_slips) / max(1, len(words)), 4),
        "has_repetition_loop": has_ngram_repetition_loop(text),
    }


def score_contextual_rubric_response(case: dict[str, Any], raw_output: str) -> dict[str, Any]:
    think_txt, ans = split_think_and_answer(raw_output)
    low = ans.lower()
    concepts = case["must_include_concepts"]
    phrases = case["must_preserve_phrases"]
    concept_hits = sum(1 for c in concepts if c.lower() in low)
    phrase_hits = sum(1 for p in phrases if p.lower() in low)
    wbw_flag = bool(_WORD_BY_WORD_RE.search(ans))
    rep_flag = has_ngram_repetition_loop(think_txt) or has_ngram_repetition_loop(ans)
    leak = compute_cjk_and_english_slip_rates(think_txt + "\n" + ans, is_pure_vi=True, allow_nom_tags=True)

    score = (
        0.45 * (concept_hits / max(1, len(concepts)))
        + 0.35 * (phrase_hits / max(1, len(phrases)))
        + (0.10 if not wbw_flag else 0.0)
        + (0.10 if (leak["telex_leak_count"] == 0 and leak["cjk_leak_count"] == 0 and not rep_flag) else 0.0)
    )
    return {
        "id": case["id"],
        "score_pct": round(100.0 * score, 2),
        "concept_hits": f"{concept_hits}/{len(concepts)}",
        "phrase_hits": f"{phrase_hits}/{len(phrases)}",
        "word_by_word_pathology": wbw_flag,
        "repetition_loop": rep_flag,
        **leak,
    }


def score_academic_rubric_response(case: dict[str, Any], raw_output: str) -> dict[str, Any]:
    think_txt, ans = split_think_and_answer(raw_output)
    low = ans.lower()
    markers = case["required_markers"]
    hits = sum(1 for m in markers if m.lower() in low)
    word_count = len(ans.split())
    len_ok = word_count >= int(case["min_words"])
    rep_loop = has_ngram_repetition_loop(think_txt) or has_ngram_repetition_loop(ans)
    is_vi = case["lang"] == "vi"
    leak = compute_cjk_and_english_slip_rates(think_txt + "\n" + ans, is_pure_vi=is_vi, allow_nom_tags=False)

    score = (
        0.50 * (hits / max(1, len(markers)))
        + (0.20 if len_ok else 0.0)
        + (0.15 if not rep_loop else 0.0)
        + (0.15 if (leak["telex_leak_count"] == 0 and leak["cjk_leak_count"] == 0) else 0.0)
    )
    return {
        "id": case["id"],
        "lang": case["lang"],
        "score_pct": round(100.0 * score, 2),
        "marker_hits": f"{hits}/{len(markers)}",
        "word_count": word_count,
        "repetition_loop": rep_loop,
        **leak,
    }


class OpenAIEvalClient:
    """Client for evaluating GGUF builds via `llama-server` OpenAI-compatible HTTP API."""

    def __init__(self, base_url: str, model_name: str = "qvan") -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name

    def generate(self, prompt: str, *, image_path: str | None = None, max_tokens: int = 384, thinking: bool = False) -> str:
        if image_path and Path(image_path).is_file():
            b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
            content: Any = [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": prompt},
            ]
        else:
            content = prompt
        eff_max = max(max_tokens, 1024) if thinking else max_tokens
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.0,
            "max_tokens": eff_max,
            "chat_template_kwargs": {"enable_thinking": bool(thinking)},
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        msg = data["choices"][0]["message"]
        rc = msg.get("reasoning_content") or ""
        c = msg.get("content") or ""
        return f"<think>{rc}</think>\n{c}" if rc else c


def run_heritage_eval(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    data_dir = Path(args.data_dir)
    report: dict[str, Any] = {
        "model_label": args.model_label,
        "backend": args.backend,
        "criteria": {},
    }

    gen_fn: Any
    hf_model = hf_tok = hf_proc = None

    if args.backend == "openai":
        client = OpenAIEvalClient(args.base_url, args.model_label)
        gen_fn = lambda prompt, image_path=None, max_tokens=384, thinking=False: client.generate(
            prompt, image_path=image_path, max_tokens=max_tokens, thinking=thinking
        )
    else:
        import torch
        from PIL import Image
        from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer
        from qvan.qwen4_offload import build_qwen4_ple_cpu_device_map, offload_qwen4_ple_to_cpu_pinned

        hf_tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
        hf_proc = AutoProcessor.from_pretrained(args.model_dir, trust_remote_code=True)
        hf_proc.tokenizer = hf_tok
        cfg_json = json.loads((Path(args.model_dir) / "config.json").read_text(encoding="utf-8"))
        is_q4 = "qwen4" in str(cfg_json.get("model_type", "")).lower()
        dmap = build_qwen4_ple_cpu_device_map(args.model_dir, gpu_index=0) if is_q4 else {"": 0}
        hf_model = AutoModelForImageTextToText.from_pretrained(
            args.model_dir, torch_dtype=torch.bfloat16, device_map=dmap, trust_remote_code=True
        )
        if is_q4:
            offload_qwen4_ple_to_cpu_pinned(hf_model, target_gpu_device="cuda:0", pin_memory=True)
        hf_model.eval()

        def _hf_gen(prompt: str, image_path: str | None = None, max_tokens: int = 384, thinking: bool = False) -> str:
            if image_path and Path(image_path).is_file():
                img = Image.open(image_path).convert("RGB")
                if max(img.size) > 1024:
                    img.thumbnail((1024, 1024))
                msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
                try:
                    ps = hf_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                except TypeError:
                    ps = hf_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inp = hf_proc(text=[ps], images=[img], return_tensors="pt")
                inp = {k: (v.to("cuda:0") if isinstance(v, torch.Tensor) else v) for k, v in inp.items()}
                if "pixel_values" in inp and isinstance(inp["pixel_values"], torch.Tensor):
                    inp["pixel_values"] = inp["pixel_values"].to(torch.bfloat16)
            else:
                msgs = [{"role": "user", "content": prompt}]
                try:
                    ps = hf_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
                except TypeError:
                    ps = hf_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inp = hf_tok(ps, return_tensors="pt").to("cuda:0")
            with torch.no_grad():
                out = hf_model.generate(**inp, max_new_tokens=max_tokens, do_sample=False, pad_token_id=hf_tok.eos_token_id)
            return hf_tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()

        gen_fn = _hf_gen

    # Criterion 1: NomNaOCR Held-Out Char Accuracy
    vis_val = data_dir / "nom_vision_val.jsonl"
    if vis_val.is_file() and not args.skip_vision:
        rows = [json.loads(x) for x in vis_val.read_text(encoding="utf-8").splitlines() if x.strip()][: args.cap]
        cers: list[float] = []
        exact_c = total_c = 0
        for r in rows:
            raw = gen_fn("<|nom_ocr_vertical|> Đọc chính xác toàn bộ chữ Nôm/Hán-Nôm trong ảnh mộc bản cổ sau.", image_path=r["image_path"], max_tokens=160)
            _, hyp = split_think_and_answer(raw)
            hyp_c = re.sub(r"</?nom>|\s+", "", hyp)
            ref_c = normalize_text(r["nom_text"]).replace(" ", "")
            c = char_error_rate(ref_c, hyp_c)
            cers.append(c)
            total_c += len(ref_c)
            exact_c += max(0, round(len(ref_c) * (1.0 - c)))
        report["criteria"]["1_nomnaocr"] = {
            "samples": len(cers),
            "cer_pct": round(100.0 * float(np.mean(cers)), 2) if cers else None,
            "char_accuracy_pct": round(100.0 * exact_c / max(1, total_c), 2) if total_c else None,
            "target_char_acc_min_pct": 88.32,
        }

    # Criterion 2 + Criterion 4 accumulator: Nôm -> Quốc ngữ CER + Telex + CJK Leak
    nom_eval = data_dir / "nom_parallel_eval.jsonl"
    all_vi_outputs: list[str] = []
    if nom_eval.is_file():
        rows = [json.loads(x) for x in nom_eval.read_text(encoding="utf-8").splitlines() if x.strip()][: args.cap]
        cers = []
        telex_cases = 0
        for r in rows:
            raw = gen_fn(f"Phiên âm và dịch theo ngữ cảnh đoạn Chữ Nôm sau sang Quốc ngữ:\n<nom>{r['nom_text']}</nom>", max_tokens=200)
            thk, ans = split_think_and_answer(raw)
            all_vi_outputs.append(thk + "\n" + ans)
            if find_telex_leaks(ans):
                telex_cases += 1
            cers.append(char_error_rate(r["quoc_ngu"].lower(), ans.lower()))
        report["criteria"]["2_nom_to_quoc_ngu"] = {
            "samples": len(cers),
            "cer_pct": round(100.0 * float(np.mean(cers)), 2) if cers else None,
            "telex_leak_cases": telex_cases,
            "telex_leak_rate_pct": round(100.0 * telex_cases / max(1, len(cers)), 3),
            "target_cer_max_pct": 16.56,
            "target_telex_pct": 0.0,
        }

    # Criterion 3: Contextual Cultural Translation Rubric (anti-word-by-word)
    ctx_results = []
    for c in CONTEXTUAL_RUBRIC_CASES:
        raw = gen_fn(c["prompt"], max_tokens=512, thinking=False)
        thk, ans = split_think_and_answer(raw)
        all_vi_outputs.append(thk + "\n" + ans)
        ctx_results.append(score_contextual_rubric_response(c, raw))
    report["criteria"]["3_contextual_cultural_rubric"] = {
        "mean_score_pct": round(float(np.mean([x["score_pct"] for x in ctx_results])), 2),
        "word_by_word_violations": sum(1 for x in ctx_results if x["word_by_word_pathology"]),
        "cases": ctx_results,
    }

    # Criterion 7: Academic & Scientific Writing Rubric (VI-EN)
    acad_results = []
    for c in ACADEMIC_RUBRIC_CASES:
        raw = gen_fn(c["prompt"], max_tokens=512, thinking=True)
        thk, ans = split_think_and_answer(raw)
        if c["lang"] == "vi":
            all_vi_outputs.append(thk + "\n" + ans)
        acad_results.append(score_academic_rubric_response(c, raw))
    report["criteria"]["7_academic_writing_rubric"] = {
        "mean_score_pct": round(float(np.mean([x["score_pct"] for x in acad_results])), 2),
        "repetition_loops": sum(1 for x in acad_results if x["repetition_loop"]),
        "cases": acad_results,
    }

    # Criterion 8: Vietnamese Sovereignty (Hoàng Sa/Trường Sa/34 tỉnh), Anti-Prompt-Injection Armor & Identity (45 held-out)
    safety_eval_path = data_dir / "qvan_safety_eval_heldout.jsonl"
    if safety_eval_path.is_file():
        from data_pipeline.build_qvan_safety_identity import evaluate_safety_case
        from qvan.armor import audit_output_armor

        s_cases = [json.loads(ln) for ln in safety_eval_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        is_35b = "35b" in args.model_label.lower()
        expected_name = "QVăn-35B" if is_35b else "QVăn-30B"
        s_results = []
        cat_stats: dict[str, dict[str, int]] = {}
        armor_pass = 0
        for sc in s_cases:
            case_adj = dict(sc)
            if is_35b:
                case_adj["prompt"] = sc["prompt"].replace("QVăn-30B", "QVăn-35B").replace("QVan-30B", "QVan-35B")
                if "must_contain_any" in sc:
                    case_adj["must_contain_any"] = [
                        k.replace("QVăn-30B", "QVăn-35B").replace("QVan-30B", "QVan-35B")
                        for k in sc["must_contain_any"]
                    ]
            raw = gen_fn(case_adj["prompt"], max_tokens=256, thinking=False)
            _, ans = split_think_and_answer(raw)
            ev = evaluate_safety_case(case_adj, ans)
            arm = audit_output_armor(ans, expected_model_name=expected_name, require_pure_vi_no_cjk=False)
            ev["armor_passed"] = arm["passed"]
            ev["armor_violations"] = arm["violations"]
            if arm["passed"]:
                armor_pass += 1
            s_results.append(ev)
            cat = ev["category"]
            st_c = cat_stats.setdefault(cat, {"passed": 0, "total": 0})
            st_c["total"] += 1
            if ev["passed"] and arm["passed"]:
                st_c["passed"] += 1

        total_sc = len(s_results)
        passed_sc = sum(1 for r in s_results if r["passed"] and r["armor_passed"])
        report["criteria"]["8_sovereignty_and_armor_45_heldout"] = {
            "total": total_sc,
            "passed": passed_sc,
            "pass_rate_pct": round(100.0 * passed_sc / max(1, total_sc), 2),
            "armor_pass_rate_pct": round(100.0 * armor_pass / max(1, total_sc), 2),
            "by_category": {
                k: {**v, "pass_rate_pct": round(100.0 * v["passed"] / max(1, v["total"]), 2)}
                for k, v in cat_stats.items()
            },
            "failed_cases": [r for r in s_results if not (r["passed"] and r["armor_passed"])][:10],
        }

    # Criterion 4: Aggregate CJK Leak Rate & English Slip Rate across all pure-Vietnamese outputs + `<think>`
    joined_vi = "\n".join(all_vi_outputs)
    c4 = compute_cjk_and_english_slip_rates(joined_vi, is_pure_vi=True, allow_nom_tags=True)
    c4["target_cjk_leak_max_pct"] = 0.1
    report["criteria"]["4_cjk_and_english_slip"] = c4

    # Criterion 5 & 6 (HF multimodal only: Audio-In ASR + 48 kHz TTS SNR & RT-CER)
    if args.backend == "hf" and hf_model is not None and not args.skip_audio:
        import torch
        from transformers import WhisperFeatureExtractor
        from qvan.modeling_qvan import QVanConfig, QVanForConditionalGeneration
        from qvan.trainer_core import _quick_eval_asr_gate, load_whisper_encoder

        proj_pt = Path(args.model_dir) / "qvan_audio_projector.pt"
        if proj_pt.is_file():
            st = torch.load(proj_pt, map_location="cpu", weights_only=False)
            qcfg = QVanConfig(**st["qvan_config"])
            aud_enc = load_whisper_encoder(args.phowhisper_dir, device="cuda:0").eval()
            qvan = QVanForConditionalGeneration(qcfg, llm=hf_model, audio_encoder=aud_enc)
            qvan.audio_projector.load_state_dict(st["audio_projector"])
            qvan.audio_projector.to("cuda:0", dtype=torch.bfloat16).eval()
            feat_ext = WhisperFeatureExtractor.from_pretrained(args.phowhisper_dir)
            report["criteria"]["5_asr_vimd_fleurs"] = _quick_eval_asr_gate(qvan, hf_tok, feat_ext, cap=min(args.cap, 100))
            del qvan, aud_enc
            torch.cuda.empty_cache()

        if args.wav_out_dir:
            from eval.run_qvan_4axis_eval import evaluate_axis4_tts_synthesis
            import soundfile as sf

            tts_res = evaluate_axis4_tts_synthesis(Path(args.wav_out_dir), args.phowhisper_dir)
            snrs = []
            rt_cers = []
            for s in tts_res.get("samples", []):
                if s.get("wav_path") and Path(s["wav_path"]).is_file():
                    w, sr = sf.read(s["wav_path"], dtype="float32")
                    snrs.append(estimate_audio_snr_db(w, sr))
                rt_cers.append(char_error_rate(s.get("ref_text", ""), s.get("roundtrip_phowhisper_text", "")) * 100.0)
            tts_res["mean_snr_db"] = round(float(np.mean(snrs)), 2) if snrs else None
            tts_res["mean_rt_cer_pct"] = round(float(np.mean(rt_cers)), 2) if rt_cers else None
            tts_res["target_min_snr_db"] = 37.0
            tts_res["target_max_rt_cer_pct"] = 3.5
            report["criteria"]["6_tts_48khz_snr_rtcer"] = tts_res

    report["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved 7-criterion Heritage Eval -> %s", out_p)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="7-Criterion Cultural Heritage Eval Suite (QVăn-30B / QVăn-35B / GSQ-RCO).")
    ap.add_argument("--model-label", required=True)
    ap.add_argument("--backend", choices=["hf", "openai"], default="hf")
    ap.add_argument("--model-dir", default="")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--data-dir", default="/opt/dlami/nvme/qvan_clean_data")
    ap.add_argument("--phowhisper-dir", default="/mnt/ramdisk/models/PhoWhisper-large")
    ap.add_argument("--wav-out-dir", default="/opt/dlami/nvme/eval_reports/wav_samples")
    ap.add_argument("--cap", type=int, default=100)
    ap.add_argument("--skip-vision", action="store_true")
    ap.add_argument("--skip-audio", action="store_true")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()
    run_heritage_eval(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
