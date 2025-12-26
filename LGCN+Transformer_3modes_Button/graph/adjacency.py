import numpy as np
import torch


def _apply_topk(A: np.ndarray, k: int) -> np.ndarray:
    """Keep top-k (largest) off-diagonal entries per row. Diagonal is preserved."""
    if k <= 0:
        return A
    n = A.shape[0]
    A2 = A.copy()
    # zero out diagonal temporarily so it doesn't take a slot
    diag = np.diag(A2).copy()
    np.fill_diagonal(A2, -np.inf)
    # argpartition for top-k
    idx = np.argpartition(A2, -k, axis=1)[:, -k:]
    mask = np.zeros_like(A2, dtype=bool)
    rows = np.arange(n)[:, None]
    mask[rows, idx] = True
    A2[~mask] = 0.0
    # restore diagonal
    np.fill_diagonal(A2, diag)
    # replace -inf back to 0 where not selected
    A2[np.isneginf(A2)] = 0.0
    return A2


def build_normalized_adjacency(
    features: np.ndarray,
    *,
    thresh: float = 0.0,
    topk: int = 0,
    abs_corr: bool = True,
    self_loop: float = 1.0,
    norm: str = "sym",
    eps: float = 1e-6,
) -> torch.Tensor:
    """Build a normalized adjacency from Pearson correlation.

    Args:
        features: (n_samples, n_channels, n_time)
        thresh: correlation magnitude threshold (after abs/sign)
        topk: keep top-k neighbors per node (0 disables). Applied after thresholding.
        abs_corr: True uses abs(corr), False keeps signed corr.
        self_loop: diagonal self-loop weight (added on top of any existing diagonal)
        norm: "sym" (D^-1/2 A D^-1/2) or "row" (D^-1 A)
        eps: numerical stability for normalization.

    Returns:
        A_norm: (n_channels, n_channels) float32 torch tensor.
    """
    n_samples, n_channels, n_time = features.shape
    reshaped = features.transpose(1, 0, 2).reshape(n_channels, -1)
    corr = np.corrcoef(reshaped)
    corr = np.nan_to_num(corr)

    A = np.abs(corr) if abs_corr else corr
    if thresh > 0:
        A[np.abs(A) < thresh] = 0.0

    # add self loops
    A = A.copy()
    A = A + np.eye(n_channels) * float(self_loop)

    # optional sparsification
    if topk and topk > 0:
        A = _apply_topk(A, int(topk))

    # ensure non-negative for normalization stability if signed
    # (row/sym norm with negative degrees can explode)
    if not abs_corr:
        A = np.clip(A, 0.0, None)

    deg = np.sum(A, axis=1)
    if norm == "row":
        D_inv = 1.0 / (deg + eps)
        A_norm = (D_inv[:, None] * A)
    else:
        # symmetric norm
        D_inv_sqrt = 1.0 / (np.sqrt(deg) + eps)
        A_norm = (D_inv_sqrt[:, None] * A) * D_inv_sqrt[None, :]

    return torch.tensor(A_norm, dtype=torch.float32)
