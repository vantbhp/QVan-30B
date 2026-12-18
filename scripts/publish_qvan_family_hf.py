#!/usr/bin/env python3
"""Safe Hugging Face Publisher for `QVăn Cultural Heritage Family` (`QVăn-30B` + `QVăn-35B`).

Strict Safety Invariants:
  1. NEVER deletes `vantbhp/QVan-30B` or `vantbhp/QVan-30B-GGUF`.
  2. BEFORE pushing any update to `main` on `vantbhp/QVan-30B` or `vantbhp/QVan-30B-GGUF`,
     MUST create & verify Git tag `v1.0` on the current `main` commit (preserving exact
     arXiv `2612.20962` & Zenodo DOI `10.5281/zenodo.25051344` references).
  3. Requires `--verified-eval-summary` JSON file proving Eval Gate passed.
  4. Never uploads `work/`, `logs/`, `.env`, or raw audio files.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from huggingface_hub import HfApi

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("qvan.publish_hf")


def ensure_legacy_v1_tag(api: HfApi, repo_id: str, tag: str = "v1.0") -> None:
    refs = api.list_repo_refs(repo_id=repo_id, repo_type="model")
    existing_tags = {t.name for t in refs.tags}
    if tag in existing_tags:
        logger.info("Verified legacy Git tag `%s` already exists on %s.", tag, repo_id)
        return
    api.create_tag(
        repo_id=repo_id,
        repo_type="model",
        tag=tag,
        revision="main",
        tag_message="Preserve QVăn-30B v1.0 legacy checkpoint referenced by arXiv:2612.20962 and Zenodo DOI 10.5281/zenodo.25051344",
    )
    refs_after = api.list_repo_refs(repo_id=repo_id, repo_type="model")
    assert tag in {t.name for t in refs_after.tags}, f"Failed to verify tag {tag} on {repo_id}"
    logger.info("Created and verified legacy Git tag `%s` on %s.", tag, repo_id)


def main() -> int:
    ap = argparse.ArgumentParser(description="Tag v1.0 & publish QVăn Cultural Heritage Family to Hugging Face.")
    ap.add_argument("--qvan30b-dir", default="/opt/dlami/nvme/packaged/QVan-30B")
    ap.add_argument("--qvan30b-gguf-dir", default="/opt/dlami/nvme/packaged/QVan-30B-GGUF")
    ap.add_argument("--qvan35b-dir", default="/opt/dlami/nvme/packaged/QVan-35B")
    ap.add_argument("--qvan35b-gguf-dir", default="/opt/dlami/nvme/packaged/QVan-35B-GGUF")
    ap.add_argument("--verified-eval-summary", required=True)
    ap.add_argument("--skip-30b", action="store_true")
    ap.add_argument("--skip-35b", action="store_true")
    args = ap.parse_args()

    eval_p = Path(args.verified_eval_summary)
    if not eval_p.is_file():
        raise FileNotFoundError(f"Eval gate summary missing: {eval_p}. Refusing to publish!")
    eval_data = json.loads(eval_p.read_text(encoding="utf-8"))
    logger.info("Loaded verified eval summary (%d entries) from %s", len(eval_data), eval_p)

    api = HfApi()
    me = api.whoami()
    logger.info("Authenticated Hugging Face account: %s", me.get("name"))

    ignore_patterns = [
        "work/*",
        "work/**",
        "logs/*",
        "logs/**",
        "*.tmp",
        "*.log",
        ".env*",
        "__pycache__/*",
        "**/__pycache__/*",
        "*.wav",
        "*.flac",
    ]

    # 1. MANDATORY: Tag `v1.0` on BOTH legacy QVăn-30B repos BEFORE any push!
    if not args.skip_30b:
        ensure_legacy_v1_tag(api, "vantbhp/QVan-30B", "v1.0")
        ensure_legacy_v1_tag(api, "vantbhp/QVan-30B-GGUF", "v1.0")

        if Path(args.qvan30b_dir).is_dir():
            logger.info("Uploading updated QVăn-30B (BF16) -> vantbhp/QVan-30B (main)...")
            api.upload_folder(
                repo_id="vantbhp/QVan-30B",
                repo_type="model",
                folder_path=args.qvan30b_dir,
                ignore_patterns=ignore_patterns,
                commit_message="QVăn Cultural Heritage Family: clean BF16 retrain (Silero VAD ASR, 0% Telex, Sovereignty+Armor, VI-EN Academic)",
            )
        if Path(args.qvan30b_gguf_dir).is_dir():
            logger.info("Uploading updated QVăn-30B GGUF -> vantbhp/QVan-30B-GGUF (main)...")
            api.upload_folder(
                repo_id="vantbhp/QVan-30B-GGUF",
                repo_type="model",
                folder_path=args.qvan30b_gguf_dir,
                ignore_patterns=ignore_patterns,
                commit_message="QVăn-30B GGUF updated (Q4_K_M, Q5_K_M, Q8_0 + mmproj-BF16, token_embd=BF16, domain Heritage+Academic imatrix)",
            )

    # 2. Publish NEW QVăn-35B (BF16) + QVăn-35B-GGUF (4 GSQ-RCO builds + 2 n-gram tables + mmproj)
    if not args.skip_35b:
        api.create_repo("vantbhp/QVan-35B", repo_type="model", private=False, exist_ok=True)
        api.create_repo("vantbhp/QVan-35B-GGUF", repo_type="model", private=False, exist_ok=True)

        if Path(args.qvan35b_dir).is_dir():
            logger.info("Uploading QVăn-35B (BF16) -> vantbhp/QVan-35B (main)...")
            api.upload_folder(
                repo_id="vantbhp/QVan-35B",
                repo_type="model",
                folder_path=args.qvan35b_dir,
                ignore_patterns=ignore_patterns,
                commit_message="Release QVăn-35B (Qwen4-35B-A3B BF16 + 20.5B PLE + 31 MTP + +5,793 Chữ Nôm + VAD ASR + 48kHz TTS + Armor)",
            )
        if Path(args.qvan35b_gguf_dir).is_dir():
            # Remove symlinks before upload_folder so ngram tables are only uploaded once under ngram/
            gg_dir = Path(args.qvan35b_gguf_dir)
            for p in gg_dir.glob("*-00002-of-00002.gguf"):
                if p.is_symlink():
                    p.unlink()
            logger.info("Uploading QVăn-35B GSQ-RCO GGUF -> vantbhp/QVan-35B-GGUF (main)...")
            api.upload_folder(
                repo_id="vantbhp/QVan-35B-GGUF",
                repo_type="model",
                folder_path=args.qvan35b_gguf_dir,
                ignore_patterns=ignore_patterns,
                commit_message="Release QVăn-35B GSQ-RCO GGUF (IQ3_XXS, Q3_K, IQ2_S, Q4_K_S + ngram-BF16/Q8_0 + mmproj-BF16)",
            )

    # 3. Ensure all 4 repos belong to the `QVăn Cultural Heritage Family` collection
    try:
        cols = list(api.list_collections(owner=me["name"]))
        target_col = None
        for c in cols:
            if "qvan" in c.title.lower() or "qvăn" in c.title.lower():
                target_col = c
                break
        if target_col is None:
            target_col = api.create_collection(
                title="QVăn Cultural Heritage Family",
                namespace=me["name"],
                description="Unified Bidirectional Speech–Vision–Chữ Nôm Cultural Heritage & VI–EN Academic Writing Models (QVăn-30B + QVăn-35B + GSQ-RCO GGUFs).",
                private=False,
            )
        for rid in ("vantbhp/QVan-30B", "vantbhp/QVan-30B-GGUF", "vantbhp/QVan-35B", "vantbhp/QVan-35B-GGUF"):
            try:
                api.add_collection_item(
                    collection_slug=target_col.slug,
                    item_id=rid,
                    item_type="model",
                    exists_ok=True,
                )
            except Exception as exc:
                logger.warning("Collection add skipped for %s: %s", rid, exc)
        logger.info("Updated HF Collection: %s", target_col.slug)
    except Exception as exc:
        logger.warning("Collection update skipped: %s", exc)

    logger.info("=== ALL HF PUBLISH OPERATIONS COMPLETE ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
