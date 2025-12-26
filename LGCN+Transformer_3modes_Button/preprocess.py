"""(Optional wrapper) Preprocess and cache EEG features.

The project provides two dataset-specific entrypoints at the project root:
  - preprocess_husm.py
  - preprocess_modma.py

This wrapper is kept only for convenience when you want a single CLI.
It never mixes datasets unless you explicitly pass BOTH --husm and --modma.
"""

import argparse

from configs.paths import HUSM_CACHE_PATH, MODMA_CACHE_PATH
from configs.training import cfg
from dataio.cache import load_or_preprocess
from dataio.husm_loader import preprocess_husm_ec
from dataio.modma_loader import preprocess_modma


def _parse_args():
    parser = argparse.ArgumentParser(description="Preprocess EEG features and cache to npz.")
    parser.add_argument("--husm", action="store_true", help="Preprocess HUSM EC")
    parser.add_argument("--modma", action="store_true", help="Preprocess MODMA")
    parser.add_argument("--force-recompute", action="store_true", help="Recompute even if cache exists")
    parser.add_argument("--no-cache", action="store_true", help="Disable cache read/write")
    parser.add_argument("--no-ica", action="store_true", help="Skip ICA")
    parser.add_argument(
        "--quiet-mapping",
        action="store_true",
        help="(MODMA only) Do not print the MODMA channel mapping table",
    )
    return parser.parse_args()


def main():
    args = _parse_args()

    if not (args.husm or args.modma):
        raise SystemExit(
            "Please choose a dataset: --husm or --modma.\n"
            "Recommended:\n"
            "  python preprocess_husm.py\n"
            "  python preprocess_modma.py\n"
        )

    use_cache = cfg.use_cache and not args.no_cache
    force_recompute = cfg.force_recompute or args.force_recompute
    use_ica = cfg.use_ica and not args.no_ica

    if args.husm:
        X, y, hit = load_or_preprocess(
            name="HUSM EC",
            cache_path=HUSM_CACHE_PATH,
            preprocess_fn=preprocess_husm_ec,
            use_cache=use_cache,
            force_recompute=force_recompute,
            use_ica=use_ica,
        )
        print(f"[HUSM EC] cache_hit={hit} | X={X.shape} | y={y.shape}")

    if args.modma:
        X, y, hit = load_or_preprocess(
            name="MODMA",
            cache_path=MODMA_CACHE_PATH,
            preprocess_fn=preprocess_modma,
            use_cache=use_cache,
            force_recompute=force_recompute,
            use_ica=use_ica,
            verbose_mapping=(not args.quiet_mapping),
        )
        print(f"[MODMA] cache_hit={hit} | X={X.shape} | y={y.shape}")


if __name__ == "__main__":
    main()
