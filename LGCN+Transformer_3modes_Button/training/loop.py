from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


class WFBHLoss(nn.Module):
    def __init__(
        self,
        alpha_pos: float = 0.25,
        alpha_neg: float = 0.75,
        gamma: float = 2.0,
        beta: float = 0.5,
    ):
        super().__init__()
        self.alpha_pos = alpha_pos
        self.alpha_neg = alpha_neg
        self.gamma = gamma
        self.beta = beta

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # z = logit_pos - logit_neg
        z = logits[:, 1] - logits[:, 0]
        y = targets.float()

        # hinge part
        hinge = torch.where(
            y == 1,
            torch.relu(1.0 - z),
            torch.relu(1.0 + z),
        )

        # focal part (binary focal on p_t)
        p = torch.sigmoid(z)
        p_t = torch.where(y == 1, p, 1.0 - p)
        alpha_t = torch.where(y == 1, self.alpha_pos, self.alpha_neg)
        focal = -alpha_t * (1 - p_t) ** self.gamma * torch.log(p_t + 1e-6)

        loss = self.beta * hinge + (1.0 - self.beta) * focal
        return loss.mean()


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    *,
    amp: bool = False,
    scaler: torch.cuda.amp.GradScaler | None = None,
    grad_clip_norm: float = 0.0,
) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    loop = tqdm(dataloader, desc="Train", leave=False)
    for X_batch, y_batch in loop:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad(set_to_none=True)

        use_amp = bool(amp and device.type == "cuda")
        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(X_batch)
            loss = criterion(logits, y_batch)

        if scaler is not None and use_amp:
            scaler.scale(loss).backward()
            if grad_clip_norm and grad_clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip_norm))
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip_norm and grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip_norm))
            optimizer.step()

        running_loss += loss.item() * X_batch.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == y_batch).sum().item()
        total += X_batch.size(0)

        loop.set_postfix(loss=loss.item(), acc=correct / max(total, 1))

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    *,
    desc: str = "Eval",
    amp: bool = False,
) -> Tuple[float, float]:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    loop = tqdm(dataloader, desc=desc, leave=False)
    for X_batch, y_batch in loop:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        use_amp = bool(amp and device.type == "cuda")
        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(X_batch)
            loss = criterion(logits, y_batch)

        running_loss += loss.item() * X_batch.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == y_batch).sum().item()
        total += X_batch.size(0)

        loop.set_postfix(loss=loss.item(), acc=correct / max(total, 1))

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc
