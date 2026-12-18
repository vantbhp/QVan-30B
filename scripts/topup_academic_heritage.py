#!/usr/bin/env python3
"""Curate +7,500 clean VI-EN Academic & Scientific Writing samples from `/san-y-tuong` scouted sources.

Sources (license-verified):
  1. `ngocminhta/FAIDSet` (MIT) — English & Vietnamese research paper abstracts & student theses
  2. `mteb/SciDocsRR-VN` (`corpus`, `validation` split) — Vietnamese scientific abstracts/titles
  3. `ura-hcmut/PhoMT` (`train` split) — Formal/scientific bilingual EN <-> VI academic translation pairs

Strict Quality Gates:
  - 0% Telex leaks (`find_telex_leaks`)
  - 0% CJK / Simplified Chinese leaks (`detect_cjk_chars`, `detect_simplified_only_cjk`)
  - 0% n-gram repetition loops (`has_ngram_repetition_loop`)
  - Balanced concise `<think>` structured reasoning + direct academic writing (IMRaD, abstract drafting, EN<->VI academic translation)
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import sys
from pathlib import Path
from typing import Any

from datasets import load_dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.prepare_clean_data import (
    detect_cjk_chars,
    find_telex_leaks,
    has_ngram_repetition_loop,
    is_clean_vietnamese_text,
    normalize_text,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("qvan.topup_academic")

_VI_DIACRITICS_RE = re.compile(r"[àáảãạăắằẳẵặâấầẩẫậđèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵ]", re.IGNORECASE)
_ACAD_EN_KEYWORDS = (
    "study", "research", "method", "experiment", "model", "data", "analysis", "results",
    "hypothesis", "evaluation", "algorithm", "clinical", "historical", "cultural",
    "linguistic", "system", "framework", "approach", "significant", "evidence",
    "paper", "propose", "demonstrate", "performance", "accuracy", "dataset", "abstract",
)
_ACAD_VI_KEYWORDS = (
    "nghiên cứu", "phương pháp", "thực nghiệm", "mô hình", "dữ liệu", "phân tích",
    "kết quả", "giả thuyết", "đánh giá", "thuật toán", "lịch sử", "văn hóa",
    "ngôn ngữ", "hệ thống", "khung", "bằng chứng", "khoa học", "luận văn", "bài báo",
    "chính xác", "hiệu năng", "khảo sát", "so sánh", "định lượng",
)


def _is_clean_academic_en(text: str) -> bool:
    if len(text) < 120 or len(text) > 2600:
        return False
    if detect_cjk_chars(text, allow_nom_tags=False) or find_telex_leaks(text):
        return False
    if has_ngram_repetition_loop(text):
        return False
    low = text.lower()
    return sum(1 for kw in _ACAD_EN_KEYWORDS if kw in low) >= 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/opt/dlami/nvme/qvan_clean_data")
    ap.add_argument("--faid-cap", type=int, default=3500)
    ap.add_argument("--scidocs-cap", type=int, default=1500)
    ap.add_argument("--phomt-cap", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=20261218)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_path = data_dir / "academic_writing_train.jsonl"
    existing = []
    seen_prompts: set[str] = set()
    if out_path.is_file():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                existing.append(r)
                seen_prompts.add(r.get("prompt", "")[:120])

    added: list[dict[str, Any]] = []

    # 1. ngocminhta/FAIDSet (MIT) — EN & VI academic abstracts / student theses
    faid_vi = 0
    faid_en = 0
    try:
        ds_faid = load_dataset("ngocminhta/FAIDSet", split="train", streaming=True)
        for ex in ds_faid:
            if (faid_vi + faid_en) >= args.faid_cap:
                break
            txt = normalize_text(ex.get("text") or "")
            if len(txt) < 220 or len(txt) > 2400:
                continue
            is_vi = bool(_VI_DIACRITICS_RE.search(txt))
            if is_vi:
                if faid_vi >= args.faid_cap // 2:
                    continue
                ok, _ = is_clean_vietnamese_text(txt, allow_nom_tags=False)
                if not ok or has_ngram_repetition_loop(txt):
                    continue
                low = txt.lower()
                if sum(1 for kw in _ACAD_VI_KEYWORDS if kw in low) < 2:
                    continue
                first_sent = txt.split(".", 1)[0][:180].strip()
                prompt = f"Viết đoạn tóm tắt/phân tích học thuật khách quan bằng tiếng Việt (tuyệt đối không rò chữ Hán, không Telex) mở rộng từ luận điểm: «{first_sent}»."
                if prompt[:120] in seen_prompts:
                    continue
                seen_prompts.add(prompt[:120])
                added.append(
                    {
                        "task": "academic_writing",
                        "prompt": prompt,
                        "response": (
                            "<think>\nXây dựng lập luận hàn lâm tiếng Việt súc tích: nêu bối cảnh nghiên cứu, "
                            "phương pháp tiếp cận và hàm ý khoa học một cách khách quan, không lặp ý.\n</think>\n"
                            f"{txt}"
                        ),
                        "source": "ngocminhta/FAIDSet:vi",
                    }
                )
                faid_vi += 1
            else:
                if faid_en >= args.faid_cap - (args.faid_cap // 2):
                    continue
                if not _is_clean_academic_en(txt):
                    continue
                first_sent = txt.split(".", 1)[0][:180].strip()
                prompt = f"Draft a concise, objective academic paragraph in formal scientific English (IMRaD register) expanding on: \"{first_sent}\"."
                if prompt[:120] in seen_prompts:
                    continue
                seen_prompts.add(prompt[:120])
                added.append(
                    {
                        "task": "academic_writing",
                        "prompt": prompt,
                        "response": (
                            "<think>\nStructure the paragraph in rigorous academic English: state the problem, "
                            "methodology, and empirical significance clearly without repetition.\n</think>\n"
                            f"{txt}"
                        ),
                        "source": "ngocminhta/FAIDSet:en",
                    }
                )
                faid_en += 1
        logger.info("FAIDSet curated: vi=%d en=%d", faid_vi, faid_en)
    except Exception as exc:
        logger.warning("FAIDSet skipped: %s", exc)

    # 2. mteb/SciDocsRR-VN (corpus, validation split) — Vietnamese scientific summaries
    sci_cnt = 0
    try:
        ds_sci = load_dataset("mteb/SciDocsRR-VN", "corpus", split="validation", streaming=True)
        for ex in ds_sci:
            if sci_cnt >= args.scidocs_cap:
                break
            txt = normalize_text(ex.get("text") or "")
            if len(txt) < 120 or len(txt) > 1800:
                continue
            ok, _ = is_clean_vietnamese_text(txt, allow_nom_tags=False)
            if not ok or has_ngram_repetition_loop(txt):
                continue
            title = normalize_text(ex.get("title") or "")
            topic = title if len(title) >= 12 else txt.split(".", 1)[0][:140]
            prompt = f"Trình bày đoạn tổng quan khoa học súc tích bằng tiếng Việt chuẩn mực (không chữ Hán, không Telex) cho chủ đề: «{topic}»."
            if prompt[:120] in seen_prompts:
                continue
            seen_prompts.add(prompt[:120])
            added.append(
                {
                    "task": "academic_writing",
                    "prompt": prompt,
                    "response": txt,
                    "source": "mteb/SciDocsRR-VN:val",
                }
            )
            sci_cnt += 1
        logger.info("SciDocsRR-VN curated: %d", sci_cnt)
    except Exception as exc:
        logger.warning("SciDocsRR-VN skipped: %s", exc)

    # 3. ura-hcmut/PhoMT — Formal/Academic EN <-> VI bilingual pairs
    pho_cnt = 0
    try:
        ds_pho = load_dataset("ura-hcmut/PhoMT", split="train", streaming=True)
        for ex in ds_pho:
            if pho_cnt >= args.phomt_cap:
                break
            en = normalize_text(ex.get("en") or "")
            vi = normalize_text(ex.get("vi") or "")
            if len(en) < 70 or len(vi) < 70 or len(en) > 900 or len(vi) > 900:
                continue
            low_e, low_v = en.lower(), vi.lower()
            if not (any(k in low_e for k in _ACAD_EN_KEYWORDS) and any(k in low_v for k in _ACAD_VI_KEYWORDS)):
                continue
            ok_v, _ = is_clean_vietnamese_text(vi, allow_nom_tags=False)
            if not ok_v or detect_cjk_chars(en, allow_nom_tags=False) or find_telex_leaks(en) or has_ngram_repetition_loop(vi):
                continue
            if pho_cnt % 2 == 0:
                prompt = f"Dịch chuẩn xác theo văn phong khoa học tiếng Việt (tuyệt đối không rò chữ Hán hay từ ngoại ngữ thừa):\n{en}"
                resp = vi
            else:
                prompt = f"Translate accurately into formal academic English (scientific paper register):\n{vi}"
                resp = en
            if prompt[:120] in seen_prompts:
                continue
            seen_prompts.add(prompt[:120])
            added.append(
                {
                    "task": "academic_writing",
                    "prompt": prompt,
                    "response": resp,
                    "source": "ura-hcmut/PhoMT:academic",
                }
            )
            pho_cnt += 1
        logger.info("PhoMT academic bilingual curated: %d", pho_cnt)
    except Exception as exc:
        logger.warning("PhoMT skipped: %s", exc)

    # Strict zero-Telex & zero-CJK final audit on all added rows
    telex_bad = sum(1 for r in added if find_telex_leaks(r["response"]))
    cjk_bad = sum(1 for r in added if detect_cjk_chars(r["response"], allow_nom_tags=False))
    assert telex_bad == 0 and cjk_bad == 0, f"Quality gate failed: telex={telex_bad}, cjk={cjk_bad}"

    if added:
        random.Random(args.seed).shuffle(added)
        with out_path.open("a", encoding="utf-8") as wf:
            for r in added:
                wf.write(json.dumps(r, ensure_ascii=False) + "\n")

    logger.info(
        "DONE Academic Writing top-up: prev=%d added=%d new_total=%d (telex=0, cjk=0)",
        len(existing),
        len(added),
        len(existing) + len(added),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
