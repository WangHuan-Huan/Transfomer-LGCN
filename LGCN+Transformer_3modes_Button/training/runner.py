"""Training runner.

This module centralizes the training pipeline so we can expose multiple
dataset-specific entrypoints (HUSM-only / MODMA-only / mixed) without
duplicating the training logic.
"""

from __future__ import annotations

import os
import random
from typing import Tuple

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from configs.paths import HUSM_CACHE_PATH, MODMA_CACHE_PATH
from configs.training import cfg
from dataio.cache import load_or_preprocess
from dataio.husm_loader import preprocess_husm_ec
from dataio.modma_loader import preprocess_modma
from graph.adjacency import build_normalized_adjacency
from models.slitranet import SLiTRANet
from training.dataset import EEGDataset
from training.loop import WFBHLoss, evaluate, train_one_epoch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)



def select_device(device: str = "auto", gpu_id: int = 0) -> torch.device:
    """Select torch.device with optional GPU index.

    device:
      - 'auto' (default): cuda if available else cpu
      - 'cuda'/'gpu': force CUDA
      - 'cpu': force CPU
    """
    device = (device or "auto").lower()
    if device == "cpu":
        return torch.device("cpu")
    if device in ("cuda", "gpu"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA requested but torch.cuda.is_available() is False. "
                "Install a CUDA-enabled PyTorch build."
            )
        torch.cuda.set_device(gpu_id)
        return torch.device(f"cuda:{gpu_id}")
    # auto
    if torch.cuda.is_available():
        torch.cuda.set_device(gpu_id)
        return torch.device(f"cuda:{gpu_id}")
    return torch.device("cpu")


def load_features(
    *,
    use_husm: bool,
    use_modma: bool,
    use_cache: bool,
    force_recompute: bool,
    use_ica: bool,
    require_cache: bool,
    # MODMA-specific knobs (ignored if use_modma=False)
    modma_verbose_mapping: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    all_X = []
    all_y = []

    if use_husm:
        if require_cache and not HUSM_CACHE_PATH.exists():
            raise FileNotFoundError(f"Missing cache: {HUSM_CACHE_PATH}")
        X_husm, y_husm, hit = load_or_preprocess(
            name="HUSM EC",
            cache_path=HUSM_CACHE_PATH,
            preprocess_fn=preprocess_husm_ec,
            use_cache=use_cache,
            force_recompute=force_recompute,
            use_ica=use_ica,
            fs_target=cfg.fs_target,
            epoch_length_sec=cfg.epoch_length_sec,
            bandpass_low=cfg.bandpass_low,
            bandpass_high=cfg.bandpass_high,
            bandpass_order=cfg.bandpass_order,
            notch_freq=cfg.notch_freq,
            notch_q=cfg.notch_q,
            st_fmin=cfg.st_fmin,
            st_fmax=cfg.st_fmax,
            st_time_bins=cfg.st_time_bins,
            st_freq_bins=cfg.st_freq_bins,
        )
        print(f"[HUSM EC] cache_hit={hit} | X={X_husm.shape} | y={y_husm.shape}")
        all_X.append(X_husm)
        all_y.append(y_husm)

    if use_modma:
        if require_cache and not MODMA_CACHE_PATH.exists():
            raise FileNotFoundError(f"Missing cache: {MODMA_CACHE_PATH}")
        X_modma, y_modma, hit = load_or_preprocess(
            name="MODMA",
            cache_path=MODMA_CACHE_PATH,
            preprocess_fn=preprocess_modma,
            use_cache=use_cache,
            force_recompute=force_recompute,
            use_ica=use_ica,
            verbose_mapping=modma_verbose_mapping,
            fs_target=cfg.fs_target,
            epoch_length_sec=cfg.epoch_length_sec,
            bandpass_low=cfg.bandpass_low,
            bandpass_high=cfg.bandpass_high,
            bandpass_order=cfg.bandpass_order,
            notch_freq=cfg.notch_freq,
            notch_q=cfg.notch_q,
            st_fmin=cfg.st_fmin,
            st_fmax=cfg.st_fmax,
            st_time_bins=cfg.st_time_bins,
            st_freq_bins=cfg.st_freq_bins,
        )
        print(f"[MODMA]   cache_hit={hit} | X={X_modma.shape} | y={y_modma.shape}")
        all_X.append(X_modma)
        all_y.append(y_modma)

    if not all_X:
        raise RuntimeError("No dataset enabled. use_husm/use_modma are both False.")

    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)
    print("Total samples:", X.shape[0], " | feature shape:", X.shape[1:])
    return X, y


def run_training(
    *,
    use_husm: bool,
    use_modma: bool,
    use_cache: bool,
    force_recompute: bool,
    use_ica: bool,
    require_cache: bool,
    # Runtime
    device: str = "auto",
    gpu_id: int = 0,
    num_workers: int = 0,
    pin_memory: bool = True,
    amp: bool = False,
    # MODMA-specific knobs
    modma_verbose_mapping: bool = True,
) -> None:
    set_seed(cfg.seed)

    X, y = load_features(
        use_husm=use_husm,
        use_modma=use_modma,
        use_cache=use_cache,
        force_recompute=force_recompute,
        use_ica=use_ica,
        require_cache=require_cache,
        modma_verbose_mapping=modma_verbose_mapping,
    )

    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X,
        y,
        test_size=(cfg.val_ratio + cfg.test_ratio),
        stratify=y,
        random_state=cfg.random_state,
    )
    rel_test_ratio = cfg.test_ratio / (cfg.val_ratio + cfg.test_ratio)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp,
        y_tmp,
        test_size=rel_test_ratio,
        stratify=y_tmp,
        random_state=cfg.random_state,
    )

    print(f"Train: {X_train.shape[0]} | Val: {X_val.shape[0]} | Test: {X_test.shape[0]}")

    A_norm = build_normalized_adjacency(
        X_train,
        thresh=cfg.adj_thresh,
        topk=cfg.adj_topk,
        abs_corr=cfg.adj_abs,
        self_loop=cfg.adj_self_loop,
        norm=cfg.adj_norm,
        eps=cfg.adj_eps,
    )
    print("A_norm shape:", A_norm.shape)

    device_t = select_device(device=device, gpu_id=gpu_id)
    print("Using device:", device_t)
    if device_t.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True


    train_ds = EEGDataset(X_train, y_train)
    val_ds = EEGDataset(X_val, y_val)
    test_ds = EEGDataset(X_test, y_test)

    loader_kwargs = dict(
        batch_size=cfg.batch_size,
        num_workers=num_workers,
        pin_memory=bool(pin_memory and device_t.type == "cuda"),
        persistent_workers=bool(num_workers and num_workers > 0),
    )
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)

    model = SLiTRANet(
        A_norm=A_norm.to(device_t, dtype=torch.float32),
        # LGCN
        in_features_lgcn=cfg.lgcn_in_features,
        hidden1=cfg.lgcn_hidden1,
        hidden2=cfg.lgcn_hidden2,
        lgcn_activation=cfg.lgcn_activation,
        lgcn_dropout=cfg.lgcn_dropout,
        lgcn_norm=cfg.lgcn_norm,
        lgcn_residual=cfg.lgcn_residual,
        # Transformer
        d_model=cfg.d_model,
        num_heads=cfg.num_heads,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
        ff_mult=cfg.ff_mult,
        d_ff=cfg.d_ff,
        # Tokenization / pooling
        token_groups=cfg.token_groups,
        pooling=cfg.pooling,
        # Head
        mlp_hidden=cfg.mlp_hidden,
        num_classes=cfg.num_classes,
    ).to(device_t)

    criterion = WFBHLoss(
        alpha_pos=cfg.alpha_pos,
        alpha_neg=cfg.alpha_neg,
        gamma=cfg.focal_gamma,
        beta=cfg.wfbh_beta,
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )

    use_amp = bool(amp and device_t.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp) if device_t.type == "cuda" else None

    best_val_acc = 0.0
    best_state = None

    for epoch in range(cfg.num_epochs):
        print(f"\nEpoch {epoch + 1}/{cfg.num_epochs}")
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device_t,
            amp=use_amp,
            scaler=scaler,
            grad_clip_norm=cfg.grad_clip_norm,
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device_t, desc="Val", amp=use_amp)

        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"  Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = model.state_dict()

    if best_state is not None:
        model.load_state_dict(best_state)

    test_loss, test_acc = evaluate(model, test_loader, criterion, device_t, desc="Test", amp=use_amp)
    print(f"\n===> Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}")
