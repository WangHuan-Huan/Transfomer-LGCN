import argparse
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from configs.training import cfg
from training.runner import run_training


def _parse_args():
    parser = argparse.ArgumentParser(description="Train SLiTRANet with cached features.")
    parser.add_argument("--force-recompute", action="store_true",
                        help="Recompute features even if cache exists.")
    parser.add_argument("--no-cache", action="store_true",
                        help="Disable cache read/write (always preprocess).")
    parser.add_argument("--no-ica", action="store_true",
                        help="Skip ICA during preprocessing.")
    parser.add_argument("--no-husm", action="store_true",
                        help="Disable HUSM dataset.")
    parser.add_argument("--no-modma", action="store_true",
                        help="Disable MODMA dataset.")
    parser.add_argument("--require-cache", action="store_true",
                        help="Fail if cache missing instead of preprocessing.")
    parser.add_argument(
        "--quiet-mapping",
        action="store_true",
        help="(MODMA only) Do not print the MODMA channel mapping table",
    )
    parser.add_argument("--device", default=cfg.device, choices=["auto","cuda","cpu"], help="Training device")
    parser.add_argument("--gpu-id", type=int, default=cfg.gpu_id, help="CUDA device index (if using cuda)")
    parser.add_argument("--num-workers", type=int, default=cfg.num_workers, help="DataLoader workers (0 is safest on Windows)")
    parser.add_argument("--no-pin-memory", action="store_true", help="Disable pin_memory for DataLoader")
    parser.add_argument("--amp", action="store_true", help="Enable CUDA Automatic Mixed Precision")
    return parser.parse_args()


def main():
    args = _parse_args()
    use_cache = cfg.use_cache and not args.no_cache
    force_recompute = cfg.force_recompute or args.force_recompute
    use_ica = cfg.use_ica and not args.no_ica
    use_husm = cfg.use_husm and not args.no_husm
    use_modma = cfg.use_modma and not args.no_modma
    require_cache = args.require_cache

    run_training(
        use_husm=use_husm,
        use_modma=use_modma,
        use_cache=use_cache,
        force_recompute=force_recompute,
        use_ica=use_ica,
        require_cache=require_cache,
        modma_verbose_mapping=(not args.quiet_mapping),
        device=args.device,
        gpu_id=args.gpu_id,
        num_workers=args.num_workers,
        pin_memory=not args.no_pin_memory,
        amp=args.amp,
    )


if __name__ == "__main__":
    main()
