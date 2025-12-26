"""Train / validate / test on MODMA only.

This script is a fixed-configuration entrypoint:
  - dataset: MODMA
  - split: train/val/test inside MODMA only

Examples:
  python train_modma.py
  python train_modma.py --quiet-mapping --require-cache
"""

from __future__ import annotations

import argparse
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from configs.training import cfg
from training.runner import run_training


def _parse_args():
    p = argparse.ArgumentParser(description="Train SLiTRANet on MODMA only")
    p.add_argument("--force-recompute", action="store_true", help="Recompute features even if cache exists")
    p.add_argument("--no-cache", action="store_true", help="Disable cache read/write (always preprocess)")
    p.add_argument("--no-ica", action="store_true", help="Skip ICA during preprocessing")
    p.add_argument("--require-cache", action="store_true", help="Fail if cache missing instead of preprocessing")
    p.add_argument("--quiet-mapping", action="store_true", help="Do not print the MODMA channel mapping table")
    p.add_argument("--device", default=cfg.device, choices=["auto", "cuda", "cpu"], help="Training device")
    p.add_argument("--gpu-id", type=int, default=cfg.gpu_id, help="CUDA device index (if using cuda)")
    p.add_argument("--num-workers", type=int, default=cfg.num_workers, help="DataLoader workers (0 is safest on Windows)")
    p.add_argument("--no-pin-memory", action="store_true", help="Disable pin_memory for DataLoader")
    p.add_argument("--amp", action="store_true", help="Enable CUDA Automatic Mixed Precision")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    use_cache = cfg.use_cache and not args.no_cache
    force_recompute = cfg.force_recompute or args.force_recompute
    use_ica = cfg.use_ica and not args.no_ica

    run_training(
        use_husm=False,
        use_modma=True,
        use_cache=use_cache,
        force_recompute=force_recompute,
        use_ica=use_ica,
        require_cache=args.require_cache,
        modma_verbose_mapping=(not args.quiet_mapping),
        device=args.device,
        gpu_id=args.gpu_id,
        num_workers=args.num_workers,
        pin_memory=not args.no_pin_memory,
        amp=args.amp,
    )


if __name__ == "__main__":
    main()
