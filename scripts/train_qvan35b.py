#!/usr/bin/env python3
"""Card 1 Trainer — Native BF16 + CPU-RAM PLE Offload Trainer for QVăn-35B (Base: Qwen/Qwen4-35B-A3B).

Runs independently on `CUDA_VISIBLE_DEVICES=1` (bound to Card 1 NUMA node via `numactl`):
  - Offloads 20.5B PLE n-gram table (~40.96 GB BF16) to NUMA-pinned CPU RAM
  - Keeps 35B MoE + Attention/DeltaNet (~67 GB BF16) in Card 1 94 GB H100 VRAM
  - Freezes 100% of MoE experts, routers, shared experts, PLE, and MTP
  - Applies LoRA BF16 (r=32, alpha=32) ONLY to Attention (q/k/v/o) + Gated DeltaNet
    (in_proj_qkv / in_proj_z / out_proj), skipping the last 4 layers for ProsodyHiddenProjector.
"""

from __future__ import annotations

import argparse
import logging
import os

from qvan.trainer_core import run_full_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


def main() -> int:
    ap = argparse.ArgumentParser(description="Train QVăn-35B on Card 1 (Native BF16 + PLE CPU-RAM Offload).")
    ap.add_argument("--config", default="configs/qvan35b_card1.yaml")
    ap.add_argument("--stage", default="all", choices=["all", "1", "2", "3", "4", "stage1", "stage2", "stage3", "stage4"])
    ap.add_argument("--dry-run-steps", type=int, default=None, help="Run N-step VRAM/NUMA smoke test per stage.")
    args = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    run_full_pipeline(args.config, is_qwen4=True, stage=args.stage, dry_run_steps=args.dry_run_steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
