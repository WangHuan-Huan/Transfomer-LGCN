"""Preprocess HUSM (EC) only.

This is a dataset-specific entrypoint (kept at project root as requested).

Examples:
  python preprocess_husm.py
  python preprocess_husm.py --force-recompute
  python preprocess_husm.py --no-ica
"""

from __future__ import annotations

import argparse

from configs.paths import HUSM_CACHE_PATH
from configs.training import cfg
from dataio.cache import load_or_preprocess
from dataio.husm_loader import preprocess_husm_ec


def _parse_args():
    p = argparse.ArgumentParser(description="Preprocess HUSM (EC) features and cache to npz")
    p.add_argument("--force-recompute", action="store_true", help="Recompute even if cache exists")
    p.add_argument("--no-cache", action="store_true", help="Disable cache read/write")
    p.add_argument("--no-ica", action="store_true", help="Skip ICA")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    use_cache = cfg.use_cache and not args.no_cache
    force_recompute = cfg.force_recompute or args.force_recompute
    use_ica = cfg.use_ica and not args.no_ica

    X, y, hit = load_or_preprocess(
        name="HUSM EC",
        cache_path=HUSM_CACHE_PATH,
        preprocess_fn=preprocess_husm_ec,
        use_cache=use_cache,
        force_recompute=force_recompute,
        use_ica=use_ica,
    )
    print(f"[HUSM EC] cache_hit={hit} | X={X.shape} | y={y.shape} | cache={HUSM_CACHE_PATH}")


if __name__ == "__main__":
    main()
