# Copyright (c) 2026 STARGO Contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Training loop: cosine lr with warmup, per-epoch validation, checkpointing."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import TrainConfig
from .data import build_datasets
from .losses import total_loss
from .models import STARGO, ModelConfig


def get_lr(epoch: int, cfg: TrainConfig) -> float:
    """LR schedule.

    - "polynomial" (paper §4.1): eta_t = eta_0 / (1 + t), the Robbins-Monro
      decay adopted for stable long-term convergence.
    - "cosine": linear warmup + cosine decay (legacy training-log baseline).
    """
    if cfg.lr_schedule == "polynomial":
        return cfg.learning_rate / (1 + epoch)
    if epoch < cfg.warmup_epochs:
        return cfg.learning_rate * (epoch + 1) / cfg.warmup_epochs
    if not cfg.cosine_lr_decay:
        return cfg.learning_rate
    # Cosine decay from learning_rate to 0 over remaining epochs.
    progress = (epoch - cfg.warmup_epochs) / max(1, cfg.epochs - cfg.warmup_epochs)
    return cfg.learning_rate * 0.5 * (1.0 + math.cos(math.pi * progress))


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str,
    cfg: TrainConfig,
    epoch: int,
) -> dict[str, float]:
    """One training epoch. Returns mean loss breakdown."""
    model.train()
    totals = {"policy": 0.0, "value": 0.0, "score": 0.0, "total": 0.0}
    count = 0
    for batch_idx, sample in enumerate(loader):
        planes = sample["input"].to(device)
        global_feats = sample["global"].to(device)
        policy_target = sample["policy_target"].to(device)
        value_target = sample["value_target"].to(device)
        score_target = sample["score_target"].to(device)

        optimizer.zero_grad()
        out = model(planes, global_feats)
        loss, breakdown = total_loss(
            out["policy_logits"],
            out["value"],
            out["score_logits"],
            policy_target,
            value_target,
            score_target,
            cfg.w_policy,
            cfg.w_value,
            cfg.w_score,
        )
        loss.backward()
        optimizer.step()

        for k in totals:
            totals[k] += breakdown[k]
        count += 1
        if cfg.log_interval > 0 and (batch_idx + 1) % cfg.log_interval == 0:
            # IterableDataset-backed loaders raise TypeError from len().
            try:
                total = len(loader)
            except TypeError:
                total = "?"
            print(f"  epoch {epoch} batch {batch_idx + 1}/{total}: "
                  f"loss={loss.item():.4f}")

    return {k: v / max(1, count) for k, v in totals.items()}


@torch.no_grad()
def validate(
    model: nn.Module, loader: DataLoader, device: str
) -> dict[str, float]:
    """Evaluate on validation set. Returns mean loss breakdown."""
    model.eval()
    totals = {"policy": 0.0, "value": 0.0, "score": 0.0, "total": 0.0}
    count = 0
    for sample in loader:
        planes = sample["input"].to(device)
        global_feats = sample["global"].to(device)
        policy_target = sample["policy_target"].to(device)
        value_target = sample["value_target"].to(device)
        score_target = sample["score_target"].to(device)

        out = model(planes, global_feats)
        loss, breakdown = total_loss(
            out["policy_logits"],
            out["value"],
            out["score_logits"],
            policy_target,
            value_target,
            score_target,
        )
        for k in totals:
            totals[k] += breakdown[k]
        count += 1

    return {k: v / max(1, count) for k, v in totals.items()}


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    cfg: TrainConfig,
    path: Path,
) -> None:
    """Save model + optimizer state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": cfg.__dict__,
        },
        path,
    )


def train(
    cfg: TrainConfig,
    resume_from: Optional[str] = None,
    model_cfg: Optional[ModelConfig] = None,
) -> dict[str, float]:
    """Full training run. Returns final validation loss breakdown."""
    device = cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu"
    print(f"device: {device}")

    # Data
    train_ds, val_ds = build_datasets(
        cfg.data_dir,
        val_fraction=cfg.val_fraction,
        max_files=cfg.max_files,
        max_npz=cfg.max_npz,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory and device == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
    )

    # Model
    model = STARGO(model_cfg if model_cfg is not None else ModelConfig()).to(device)
    print(f"model params: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )

    # Resume
    start_epoch = 0
    if resume_from:
        ckpt = torch.load(resume_from, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        print(f"resumed from epoch {start_epoch}")

    # Training
    best_val = float("inf")
    for epoch in range(start_epoch, cfg.epochs):
        lr = get_lr(epoch, cfg)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        t0 = time.time()
        train_losses = train_epoch(model, train_loader, optimizer, device, cfg, epoch)
        val_losses = validate(model, val_loader, device)
        elapsed = time.time() - t0

        print(
            f"epoch {epoch}: lr={lr:.2e} "
            f"train[pol={train_losses['policy']:.4f} val={train_losses['value']:.4f} "
            f"scr={train_losses['score']:.4f} tot={train_losses['total']:.4f}] "
            f"val[pol={val_losses['policy']:.4f} val={val_losses['value']:.4f} "
            f"scr={val_losses['score']:.4f} tot={val_losses['total']:.4f}] "
            f"({elapsed:.1f}s)"
        )

        if val_losses["total"] < best_val:
            best_val = val_losses["total"]
            save_checkpoint(model, optimizer, epoch, cfg, Path(cfg.checkpoint_dir) / "best.pt")

        if (epoch + 1) % cfg.checkpoint_interval == 0:
            save_checkpoint(
                model, optimizer, epoch, cfg, Path(cfg.checkpoint_dir) / f"epoch_{epoch}.pt"
            )

    return val_losses
