from pathlib import Path
from typing import Callable, Tuple

import numpy as np

from configs.paths import PROCESSED_DIR


def _ensure_processed_dir() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def _load_npz(cache_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    data = np.load(cache_path)
    return data["X"], data["y"]


def _save_npz(cache_path: Path, X: np.ndarray, y: np.ndarray) -> None:
    _ensure_processed_dir()
    np.savez_compressed(cache_path, X=X, y=y)


def load_or_preprocess(
    name: str,
    cache_path: Path,
    preprocess_fn: Callable[..., Tuple[np.ndarray, np.ndarray]],
    use_cache: bool = True,
    force_recompute: bool = False,
    **preprocess_kwargs,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """
    Returns X, y, is_cache_hit.
    """
    if use_cache and cache_path.exists() and not force_recompute:
        X, y = _load_npz(cache_path)
        return X, y, True

    X, y = preprocess_fn(**preprocess_kwargs)
    if use_cache:
        _save_npz(cache_path, X, y)
    return X, y, False


if __name__ == "__main__":
    import argparse
    from dataio.husm_loader import preprocess_husm_ec
    from dataio.modma_loader import preprocess_modma
    from configs.paths import HUSM_CACHE_PATH, MODMA_CACHE_PATH

    parser = argparse.ArgumentParser(description="Preprocess and cache EEG features.")
    parser.add_argument("--husm", action="store_true", help="Preprocess HUSM EC data")
    parser.add_argument("--modma", action="store_true", help="Preprocess MODMA data")
    parser.add_argument("--no-cache", action="store_true", help="Disable cache saving/loading")
    parser.add_argument("--force", action="store_true", help="Force recompute even if cache exists")
    parser.add_argument("--no-ica", action="store_true", help="Skip ICA during preprocessing")
    args = parser.parse_args()

    use_cache = not args.no_cache
    use_ica = not args.no_ica

    if args.husm:
        X, y, hit = load_or_preprocess(
            name="HUSM EC",
            cache_path=HUSM_CACHE_PATH,
            preprocess_fn=preprocess_husm_ec,
            use_cache=use_cache,
            force_recompute=args.force,
            use_ica=use_ica,
        )
        print(f"HUSM EC -> X {X.shape}, y {y.shape}, cache_hit={hit}")

    if args.modma:
        X, y, hit = load_or_preprocess(
            name="MODMA",
            cache_path=MODMA_CACHE_PATH,
            preprocess_fn=preprocess_modma,
            use_cache=use_cache,
            force_recompute=args.force,
            use_ica=use_ica,
        )
        print(f"MODMA -> X {X.shape}, y {y.shape}, cache_hit={hit}")

    if not args.husm and not args.modma:
        parser.print_help()
