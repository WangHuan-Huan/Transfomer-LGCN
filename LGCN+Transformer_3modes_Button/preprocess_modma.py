"""Preprocess MODMA only.

This is a dataset-specific entrypoint (kept at project root as requested).
MODMA pipeline includes an explicit channel-mapping step (MODMA129 -> HUSM19).

Examples:
  python preprocess_modma.py
  python preprocess_modma.py --force-recompute
  python preprocess_modma.py --quiet-mapping
"""

from __future__ import annotations

import argparse

from configs.paths import MODMA_CACHE_PATH
from configs.training import cfg
from dataio.cache import load_or_preprocess
from dataio.modma_loader import preprocess_modma


def _parse_args():
    p = argparse.ArgumentParser(description="Preprocess MODMA features and cache to npz")
    p.add_argument("--force-recompute", action="store_true", help="Recompute even if cache exists")
    p.add_argument("--no-cache", action="store_true", help="Disable cache read/write")
    p.add_argument("--no-ica", action="store_true", help="Skip ICA")
    p.add_argument(
        "--quiet-mapping",
        action="store_true",
        help="Do not print the MODMA channel mapping table",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    use_cache = cfg.use_cache and not args.no_cache
    force_recompute = cfg.force_recompute or args.force_recompute
    use_ica = cfg.use_ica and not args.no_ica

    X, y, hit = load_or_preprocess(
        name="MODMA",
        cache_path=MODMA_CACHE_PATH,
        preprocess_fn=preprocess_modma,
        use_cache=use_cache,
        force_recompute=force_recompute,
        use_ica=use_ica,
        verbose_mapping=(not args.quiet_mapping),
    )
    print(f"[MODMA] cache_hit={hit} | X={X.shape} | y={y.shape} | cache={MODMA_CACHE_PATH}")


if __name__ == "__main__":
    main()
