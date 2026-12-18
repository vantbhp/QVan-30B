#!/usr/bin/env python3
"""Card 0 Trainer — Clean Native BF16 Retrain for QVăn-30B (Base: Qwen/Qwen3.8-27B).

NEVER trains on top of QVan-30B v1.0 checkpoints (eliminates Telex, word-by-word translation,
and <think> loops cleanly from scratch). Runs independently on `CUDA_VISIBLE_DEVICES=0`.
"""

from __future__ import annotations

import argparse
import logging
import os

from qvan.trainer_core import run_full_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


def main() -> int:
    ap = argparse.ArgumentParser(description="Train QVăn-30B cleanly on Card 0 (Native BF16).")
    ap.add_argument("--config", default="configs/qvan30b_card0.yaml")
    ap.add_argument("--stage", default="all", choices=["all", "1", "2", "3", "4", "stage1", "stage2", "stage3", "stage4"])
    ap.add_argument("--dry-run-steps", type=int, default=None, help="Run N-step VRAM/NUMA smoke test per stage.")
    args = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    run_full_pipeline(args.config, is_qwen4=False, stage=args.stage, dry_run_steps=args.dry_run_steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
