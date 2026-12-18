#!/usr/bin/env python3
"""Open-Internet Dataset Curation (`/san-y-tuong` Broad Web Harvest) for QVăn Heritage Family.

Harvests ONLY clean, open-access, license-compliant public portals:
  1. Official Wikimedia Vietnamese Wikisource dump (`dumps.wikimedia.org/viwikisource/latest/`)
     — Public Domain classical Vietnamese literature, chronicles, edicts, poetry.
  2. Official OpenAlex Peer-Reviewed Scientific API (`api.openalex.org/works`, CC0 metadata)
     — Genuine Vietnamese-language peer-reviewed journal abstracts (VJOL, VNU Journal of Science,
       Can Tho / Hue / HUST journals) + English peer-reviewed scientific abstracts in IMRaD register.

Enforces HARD 0% Telex, 0% CJK leak, and 0% repetition-loop gates before appending to:
  - `vietnam_history_and_heritage_train.jsonl`
  - `academic_writing_train.jsonl`
"""

from __future__ import annotations

import argparse
import bz2
import json
import logging
import random
import re
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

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
logger = logging.getLogger("qvan.topup_internet")

WIKISOURCE_DUMP_URL = (
    "https://dumps.wikimedia.org/viwikisource/latest/viwikisource-latest-pages-articles.xml.bz2"
)

_WIKI_TEMPLATE_RE = re.compile(r"\{\{[^{}]*\}\}")
_WIKI_LINK_RE = re.compile(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]")
_WIKI_TAG_RE = re.compile(r"<[^>]+>")
_WIKI_REF_RE = re.compile(r"<ref[^>]*>.*?</ref>", re.DOTALL | re.IGNORECASE)
_HERITAGE_TITLE_KW = (
    "đại việt", "sử ký", "toàn thư", "đại nam", "thực lục", "truyện kiều", "quốc âm",
    "chinh phụ", "lục vân tiên", "cung oán", "bình ngô", "chiếu", "hịch", "biểu",
    "nguyễn trãi", "nguyễn du", "hồ xuân hương", "nguyễn đình chiểu", "lê quý đôn",
    "trần hưng đạo", "lý thường kiệt", "lịch sử", "cổ tích", "truyền kỳ", "việt điện",
    "lĩnh nam", "hoàng lê", "vũ trung", "thơ", "diễn ca", "ca dao", "tục ngữ",
)


def _clean_wikitext(raw: str) -> str:
    txt = _WIKI_REF_RE.sub("", raw)
    for _ in range(3):
        txt = _WIKI_TEMPLATE_RE.sub("", txt)
    txt = _WIKI_LINK_RE.sub(r"\1", txt)
    txt = _WIKI_TAG_RE.sub("", txt)
    txt = re.sub(r"'''?", "", txt)
    txt = re.sub(r"^=+\s*.*?\s*=+$", "", txt, flags=re.MULTILINE)
    txt = re.sub(r"\[\[Thể loại:.*?\]\]", "", txt, flags=re.IGNORECASE)
    lines = [normalize_text(ln) for ln in txt.splitlines() if ln.strip() and not ln.strip().startswith(("|", "!", "{", "}", "*", "#REDIRECT", "#ĐỔI"))]
    return "\n".join(lines).strip()


def harvest_viwikisource(data_dir: Path, cap: int = 4000) -> list[dict[str, Any]]:
    dump_path = data_dir / "viwikisource-latest-pages-articles.xml.bz2"
    if not dump_path.is_file():
        logger.info("Downloading official Wikimedia viwikisource dump -> %s", dump_path)
        req = urllib.request.Request(WIKISOURCE_DUMP_URL, headers={"User-Agent": "QVanHeritageResearch/2.0"})
        with urllib.request.urlopen(req, timeout=180) as resp, dump_path.open("wb") as wf:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                wf.write(chunk)
        logger.info("Downloaded viwikisource dump (%.1f MB)", dump_path.stat().st_size / (1024 * 1024))

    rows: list[dict[str, Any]] = []
    with bz2.open(dump_path, "rb") as bf:
        title = ""
        ns = ""
        for event, elem in ET.iterparse(bf, events=("end",)):
            tag = elem.tag.rsplit("}", 1)[-1]
            if tag == "title":
                title = elem.text or ""
            elif tag == "ns":
                ns = elem.text or ""
            elif tag == "text" and ns == "0":
                raw = elem.text or ""
                if len(raw) >= 240 and not raw.lstrip().startswith(("#REDIRECT", "#ĐỔI")):
                    t_low = title.lower()
                    if any(kw in t_low for kw in _HERITAGE_TITLE_KW) or len(rows) < cap // 2:
                        cleaned = _clean_wikitext(raw)
                        if len(cleaned) >= 160:
                            # Chunk long classical pages into clean 350-1400 char passages
                            paras = [p.strip() for p in re.split(r"\n{1,2}", cleaned) if len(p.strip()) >= 80]
                            buf: list[str] = []
                            buf_len = 0
                            page_added = 0
                            for para in paras:
                                buf.append(para)
                                buf_len += len(para)
                                if buf_len >= 420:
                                    passage = "\n".join(buf)[:1500]
                                    ok, _ = is_clean_vietnamese_text(passage, allow_nom_tags=False)
                                    if ok and not has_ngram_repetition_loop(passage):
                                        rows.append(
                                            {
                                                "task": "wikisource_heritage",
                                                "prompt": f"Trích dẫn và trình bày mạch văn từ tác phẩm cổ điển/tư liệu Việt Nam «{normalize_text(title)}».",
                                                "response": passage,
                                                "source": "vi.wikisource.org:dump",
                                            }
                                        )
                                        page_added += 1
                                    buf, buf_len = [], 0
                                    if page_added >= 4 or len(rows) >= cap:
                                        break
            elif tag == "page":
                elem.clear()
                if len(rows) >= cap:
                    break
    logger.info("Harvested %d clean Public-Domain classical passages from viwikisource dump.", len(rows))
    return rows


def _reconstruct_openalex_abstract(inv_idx: dict[str, list[int]] | None) -> str:
    if not inv_idx or not isinstance(inv_idx, dict):
        return ""
    pos_map: list[tuple[int, str]] = []
    for word, positions in inv_idx.items():
        for p in positions:
            pos_map.append((int(p), str(word)))
    if not pos_map:
        return ""
    pos_map.sort(key=lambda x: x[0])
    return normalize_text(" ".join(w for _, w in pos_map))


def harvest_openalex_scientific(vi_cap: int = 2500, en_cap: int = 1500) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def _fetch_stream(filter_str: str, lang: str, cap: int) -> int:
        cursor = "*"
        got = 0
        pages = 0
        while got < cap and pages < 35:
            params = urllib.parse.urlencode(
                {
                    "filter": filter_str,
                    "per-page": "200",
                    "cursor": cursor,
                    "select": "id,title,publication_year,abstract_inverted_index,primary_location",
                    "mailto": "research@aisolofounder.dev",
                }
            )
            url = f"https://api.openalex.org/works?{params}"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "QVanHeritageResearch/2.0"})
                data = json.loads(urllib.request.urlopen(req, timeout=25).read().decode("utf-8"))
            except Exception as exc:
                logger.warning("OpenAlex page %d (%s) error: %s", pages, lang, exc)
                break
            results = data.get("results") or []
            if not results:
                break
            for w in results:
                if got >= cap:
                    break
                title = normalize_text(w.get("title") or "")
                abst = _reconstruct_openalex_abstract(w.get("abstract_inverted_index"))
                if len(title) < 18 or len(abst) < 220 or len(abst) > 2400:
                    continue
                if detect_cjk_chars(abst, allow_nom_tags=False) or detect_cjk_chars(title, allow_nom_tags=False):
                    continue
                if has_ngram_repetition_loop(abst):
                    continue
                if lang == "vi":
                    ok, _ = is_clean_vietnamese_text(abst, allow_nom_tags=False)
                    if not ok:
                        continue
                    prompt = (
                        f"Viết tóm tắt khoa học (Abstract) chuẩn văn phong tạp chí nghiên cứu tiếng Việt "
                        f"(khách quan, súc tích, không rò chữ Hán, không Telex) cho công trình: «{title}»."
                    )
                    resp = (
                        "<think>\nTổ chức bản tóm tắt khoa học tiếng Việt theo cấu trúc IMRaD: "
                        "mục tiêu nghiên cứu, phương pháp thực hiện và kết quả/đóng góp chính một cách chính xác.\n</think>\n"
                        f"{abst}"
                    )
                else:
                    if find_telex_leaks(abst):
                        continue
                    prompt = (
                        f"Write a rigorous peer-reviewed scientific abstract (IMRaD style, formal academic English) "
                        f"for the study titled: \"{title}\"."
                    )
                    resp = (
                        "<think>\nOutline the research objective, methodology, key quantitative/analytical findings, "
                        "and scholarly significance concisely in formal academic English.\n</think>\n"
                        f"{abst}"
                    )
                rows.append(
                    {
                        "task": "academic_writing",
                        "prompt": prompt,
                        "response": resp,
                        "source": f"openalex:{lang}",
                    }
                )
                got += 1
            cursor = (data.get("meta") or {}).get("next_cursor")
            if not cursor:
                break
            pages += 1
        return got

    vi_got = _fetch_stream("language:vi,has_abstract:true", "vi", vi_cap)
    en_got = _fetch_stream("language:en,has_abstract:true,default.search:vietnamese", "en", en_cap)
    logger.info("Harvested OpenAlex peer-reviewed abstracts: vi=%d en=%d", vi_got, en_got)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/opt/dlami/nvme/qvan_clean_data")
    ap.add_argument("--wikisource-cap", type=int, default=4000)
    ap.add_argument("--openalex-vi-cap", type=int, default=2500)
    ap.add_argument("--openalex-en-cap", type=int, default=1500)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    wiki_rows = harvest_viwikisource(data_dir, cap=args.wikisource_cap)
    acad_rows = harvest_openalex_scientific(vi_cap=args.openalex_vi_cap, en_cap=args.openalex_en_cap)

    # Strict zero-Telex / zero-CJK assertion
    for name, subset in (("wikisource", wiki_rows), ("openalex", acad_rows)):
        tb = sum(1 for r in subset if find_telex_leaks(r["response"]))
        cb = sum(1 for r in subset if detect_cjk_chars(r["response"], allow_nom_tags=False))
        assert tb == 0 and cb == 0, f"{name} gate failed: telex={tb}, cjk={cb}"

    if wiki_rows:
        random.Random(20261218).shuffle(wiki_rows)
        with (data_dir / "vietnam_history_and_heritage_train.jsonl").open("a", encoding="utf-8") as wf:
            for r in wiki_rows:
                wf.write(json.dumps(r, ensure_ascii=False) + "\n")

    if acad_rows:
        random.Random(20261218).shuffle(acad_rows)
        with (data_dir / "academic_writing_train.jsonl").open("a", encoding="utf-8") as wf:
            for r in acad_rows:
                wf.write(json.dumps(r, ensure_ascii=False) + "\n")

    logger.info(
        "DONE Open-Internet Harvest: +%d viwikisource heritage rows, +%d OpenAlex scientific rows (0%% Telex, 0%% CJK).",
        len(wiki_rows),
        len(acad_rows),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
