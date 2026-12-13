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


def _vram_str(device: str) -> str:
    """Live VRAM usage (allocated/reserved GiB) for terminal logging."""
    if device != "cuda" or not torch.cuda.is_available():
        return ""
    alloc = torch.cuda.memory_allocated() / 2**30
    reserved = torch.cuda.memory_reserved() / 2**30
    return f" vram={alloc:.1f}/{reserved:.1f}GB"


def _human_count(n: float) -> str:
    """Compact sample-count formatting for progress lines (6.61M / 412.3k)."""
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return f"{int(n)}"


class ModelEMA:
    """Exponential moving average of the *full* state_dict (params + BN buffers).

    KataGo-style: validation and best.pt use the EMA weights — smoother and
    typically better than the raw training trajectory. The model has
    BatchNorm2d layers, so buffers (running_mean/var) must be averaged too or
    eval-mode statistics would mismatch; non-float buffers (e.g.
    num_batches_tracked) are copied through unchanged so strict
    ``load_state_dict`` keeps working.
    """

    def __init__(self, model: nn.Module, decay: float):
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().clone() for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if v.is_floating_point():
                s.mul_(d).add_(v.detach(), alpha=1.0 - d)
            else:
                s.copy_(v)

    def reinit_from(self, model: nn.Module) -> None:
        """Reset the shadow to the model's current weights (resume from a
        checkpoint saved without EMA state)."""
        self.shadow = {
            k: v.detach().clone() for k, v in model.state_dict().items()
        }


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str,
    cfg: TrainConfig,
    epoch: int,
    pos: Optional[dict] = None,
    resume_batches: int = 0,
    ema: Optional[ModelEMA] = None,
) -> dict[str, float]:
    """One training epoch. Returns mean loss breakdown + "rate" (samples/s).

    ``pos`` is a shared progress dict ({"epoch", "batches_done", "best_val"})
    updated on every trained batch so the caller's KeyboardInterrupt handler
    can persist the exact resume point. ``resume_batches`` skips that many
    already-consumed batches at epoch start (resume from an in-epoch
    interrupt checkpoint); the skip re-reads data but performs no training.
    """
    model.train()
    totals = {"policy": 0.0, "value": 0.0, "score": 0.0, "total": 0.0}
    win = dict(totals)  # current logging window; printed as per-component means
    count = 0
    samples_done = 0
    gn_sum = 0.0  # cumulative pre-clip grad norm (epoch mean in summary)
    win_gn = 0.0  # grad-norm mean over the current logging window
    t_start = time.time()
    lr = get_lr(epoch, cfg)
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    # IterableDataset-backed loaders raise TypeError from len(): streaming
    # archives have no computable batch total, so progress lines fall back to
    # cumulative-sample counts instead of a meaningless "?" denominator.
    try:
        n_batches = len(loader)
    except TypeError:
        n_batches = 0
    if resume_batches > 0:
        print(
            f"epoch {epoch}: start (lr={lr:.2e}, batch={cfg.batch_size}, "
            f"replay-skipping {resume_batches} consumed batches — re-reading data, no training compute)",
            flush=True,
        )
    else:
        print(f"epoch {epoch}: start (lr={lr:.2e}, batch={cfg.batch_size})", flush=True)
    for batch_idx, sample in enumerate(loader):
        if resume_batches and batch_idx < resume_batches:
            continue  # already trained before the interrupt; skip without logging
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
        # Clip the global grad norm (inf = no-op clip that still returns the
        # norm, so monitoring works whether clipping is on or off).
        gn = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            cfg.max_grad_norm if cfg.max_grad_norm > 0 else float("inf"),
        )
        optimizer.step()
        if ema is not None:
            ema.update(model)

        for k in totals:
            totals[k] += breakdown[k]
            win[k] += breakdown[k]
        gn_sum += float(gn)
        win_gn += float(gn)
        count += 1
        samples_done += planes.shape[0]
        # Absolute trained-batch position within the epoch (count is
        # per-process; resume_batches offsets it when continuing an epoch).
        done_abs = resume_batches + count
        if pos is not None:
            pos["epoch"] = epoch
            pos["batches_done"] = done_abs
        # Mid-epoch interrupt checkpoint: any session is resumable, not just
        # ones that finished a whole epoch (~7.5 h on full data).
        if cfg.checkpoint_batches > 0 and count % cfg.checkpoint_batches == 0:
            path = Path(cfg.checkpoint_dir) / "interrupt.pt"
            save_checkpoint(
                model,
                optimizer,
                epoch,
                cfg,
                path,
                batches_done=done_abs,
                best_val=(pos or {}).get("best_val", float("inf")),
                ema=ema,
            )
            print(
                f"  [ckpt] saved {path} (epoch {epoch}, batch {done_abs}, "
                f"{_human_count(samples_done)} samples)",
                flush=True,
            )
        if cfg.log_interval > 0 and (batch_idx + 1) % cfg.log_interval == 0:
            elapsed = time.time() - t_start
            rate = samples_done / max(1e-6, elapsed)
            # NB: not named `pos` — that's the shared resume-point dict.
            bpos = f"{batch_idx + 1}/{n_batches}" if n_batches else f"{batch_idx + 1}"
            pct = f" ({100.0 * (batch_idx + 1) / n_batches:.1f}%)" if n_batches else ""
            w = min(cfg.log_interval, batch_idx + 1)
            print(
                f"  epoch {epoch} batch {bpos}{pct}: "
                f"pol={win['policy'] / w:.4f} value={win['value'] / w:.4f} "
                f"scr={win['score'] / w:.4f} tot={win['total'] / w:.4f} "
                f"gn={win_gn / w:.2f} | "
                f"{rate:.0f} samples/s, {_human_count(samples_done)} seen, {elapsed:.0f}s"
                f"{_vram_str(device)}",
                flush=True,
            )
            win = {k: 0.0 for k in win}
            win_gn = 0.0

    # Epoch fully trained: mark pos as "epoch done" (batches_done=0) so an
    # interrupt during the *validation* pass resumes at the next epoch instead
    # of replay-skipping the whole epoch's data.
    if pos is not None:
        pos["epoch"] = epoch
        pos["batches_done"] = 0
    out = {k: v / max(1, count) for k, v in totals.items()}
    out["rate"] = samples_done / max(1e-6, time.time() - t_start)
    out["gn"] = gn_sum / max(1, count)
    return out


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
    batches_done: int = 0,
    best_val: float = float("inf"),
    ema: Optional[ModelEMA] = None,
) -> None:
    """Save model + optimizer state (+ EMA shadow when enabled).

    ``batches_done`` distinguishes the two resume semantics: 0 = epoch
    ``epoch`` fully trained (resume continues at ``epoch + 1``); >0 = interrupt
    point *inside* epoch ``epoch`` after ``batches_done`` trained batches
    (resume continues at ``epoch``, replay-skipping those batches).

    ``model_state_dict`` stays the raw training weights (resume path);
    ``ema_state_dict`` carries the EMA shadow — export_weights.py prefers it,
    and best.pt is the artifact downstream consumers load.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "batches_done": batches_done,
        "best_val": best_val,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": cfg.__dict__,
    }
    if ema is not None:
        payload["ema_state_dict"] = ema.shadow
    torch.save(payload, path)


def calibrate_batch_size(
    model: nn.Module, mc: ModelConfig, cfg: TrainConfig, device: str
) -> int:
    """Find the largest batch size that fits the VRAM target via probe runs.

    Doubling search from 16: each probe does a real forward+backward+optimizer
    step on dummy data (so AdamW state allocations count too), measures peak
    CUDA memory, and stops at the first size that exceeds the target or OOMs.
    The chosen size applies a 0.85 safety factor against fragmentation and
    real-batch variance. GPU-only; other devices return the configured size.
    """
    if device != "cuda" or not torch.cuda.is_available():
        return cfg.batch_size

    free, _total = torch.cuda.mem_get_info()
    target = min(int(cfg.vram_target_gb * 2**30), int(free * 0.92))
    print(
        f"[auto-batch] free VRAM {free / 2**30:.1f}GB, target {target / 2**30:.1f}GB "
        f"(cfg {cfg.vram_target_gb:.0f}GB)",
        flush=True,
    )

    # lr=0 probe optimizer: allocates AdamW state without moving weights.
    opt = torch.optim.AdamW(model.parameters(), lr=0.0)

    def probe(b: int) -> float:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        planes = torch.randn(b, mc.num_planes, mc.board, mc.board, device=device)
        gfeats = torch.randn(b, mc.global_dim, device=device)
        out = model(planes, gfeats)
        loss, _ = total_loss(
            out["policy_logits"],
            out["value"],
            out["score_logits"],
            torch.zeros_like(out["policy_logits"]),
            torch.zeros_like(out["value"]),
            torch.zeros_like(out["score_logits"]),
            cfg.w_policy,
            cfg.w_value,
            cfg.w_score,
        )
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        return torch.cuda.max_memory_allocated()

    best = 0
    b = 16
    while b <= 8192:
        try:
            peak = probe(b)
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            print(f"[auto-batch] OOM at batch {b}, stopping search", flush=True)
            break
        print(f"[auto-batch] batch {b}: peak {peak / 2**30:.1f}GB", flush=True)
        if peak > target:
            break
        best = b
        b *= 2

    if best == 0:
        raise RuntimeError(
            f"cannot fit even batch 16 within the {target / 2**30:.1f}GB VRAM target; "
            "free GPU memory or lower --vram-target-gb"
        )
    final = max(8, int(best * 0.85))
    if cfg.max_batch > 0 and final > cfg.max_batch:
        # Filling VRAM with batch size trades away optimizer steps: batch 1740
        # gives ~70 steps/epoch on the 32-archive slice, which plateaus the
        # loss. --max-batch caps it when step count matters more than VRAM.
        print(
            f"[auto-batch] capping {final} -> {cfg.max_batch} (--max-batch); "
            "more optimizer steps per epoch, less VRAM used",
            flush=True,
        )
        final = cfg.max_batch
    torch.cuda.empty_cache()
    print(
        f"[auto-batch] chosen batch_size={final} (largest fitting probe {best}, "
        f"safety 0.85)",
        flush=True,
    )
    return final


def train(
    cfg: TrainConfig,
    resume_from: Optional[str] = None,
    model_cfg: Optional[ModelConfig] = None,
) -> dict[str, float]:
    """Full training run. Returns final validation loss breakdown."""
    device = cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu"
    print(f"device: {device}")

    if device == "cuda" and torch.cuda.is_available():
        # TF32 tensor-core path (Ampere+, e.g. RTX 5090): large matmul/conv
        # throughput gain at negligible accuracy cost — the fp32-training
        # analogue of KataGo's fp16 net compute.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        print("[gpu] TF32 enabled (matmul + cudnn, float32 matmul precision 'high')")

    # Model (built before the DataLoader so VRAM auto-calibration can resize
    # the batch before workers are spawned).
    mc = model_cfg if model_cfg is not None else ModelConfig()
    model = STARGO(mc).to(device)
    print(f"model params: {sum(p.numel() for p in model.parameters()):,}")

    if cfg.auto_batch:
        cfg.batch_size = calibrate_batch_size(model, mc, cfg, device)

    # Data
    train_ds, val_ds = build_datasets(
        cfg.data_dir,
        val_fraction=cfg.val_fraction,
        max_files=cfg.max_files,
        max_npz=cfg.max_npz,
        val_max_npz=cfg.val_max_npz,
    )
    # persistent_workers keeps the worker processes (and their tar/gzip
    # streams) alive across epochs — without it every epoch re-pays the full
    # worker spawn + archive-open cost (observed ~280 s/epoch in the 12-06 log).
    common_loader: dict = {}
    if cfg.num_workers > 0:
        common_loader = dict(
            persistent_workers=True,
            prefetch_factor=4 if cfg.num_workers <= 8 else 2,
        )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory and device == "cuda",
        **common_loader,
    )
    # Val has few archives (held-out days); spawning train-sized worker pools
    # for it wastes minutes per epoch on idle workers.
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=min(cfg.num_workers, 4),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )

    # Weight EMA (KataGo-style): shadow of the full state_dict, updated after
    # every optimizer step; validation and best.pt use the EMA weights.
    ema: Optional[ModelEMA] = None
    if cfg.ema_decay > 0:
        ema = ModelEMA(model, cfg.ema_decay)
        print(
            f"[ema] decay={cfg.ema_decay} enabled "
            "(validation and best.pt use EMA weights; window ≈ "
            f"{int(1 / (1 - cfg.ema_decay))} steps)",
            flush=True,
        )

    # Resume
    start_epoch = 0
    resume_batches = 0
    best_val = float("inf")
    if resume_from:
        ckpt = torch.load(resume_from, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if ema is not None:
            ema_state = ckpt.get("ema_state_dict")
            if ema_state:
                ema.shadow = {k: v.to(device) for k, v in ema_state.items()}
            else:
                # Older checkpoint without EMA: restart the shadow from the
                # resumed weights (re-converges within ~1/(1-decay) steps).
                ema.reinit_from(model)
        batches_done = ckpt.get("batches_done", 0)
        if batches_done > 0:
            # In-epoch interrupt point: continue the *same* epoch, skipping
            # the batches already trained (data is replay-read, not recomputed).
            start_epoch = ckpt["epoch"]
            resume_batches = batches_done
        else:
            start_epoch = ckpt["epoch"] + 1
        best_val = ckpt.get("best_val", float("inf"))
        if resume_batches:
            print(
                f"resumed from epoch {start_epoch} @ {resume_batches} batches "
                f"(best_val={best_val:.4f})"
            )
        else:
            print(f"resumed from epoch {start_epoch} (best_val={best_val:.4f})")

    # Training
    # pos tracks the exact resume point; updated on every trained batch inside
    # train_epoch. Initialized to "last fully completed epoch, nothing skipped".
    pos = {"epoch": start_epoch - 1, "batches_done": 0, "best_val": best_val}
    try:
        for epoch in range(start_epoch, cfg.epochs):
            lr = get_lr(epoch, cfg)
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            t0 = time.time()
            train_losses = train_epoch(
                model,
                train_loader,
                optimizer,
                device,
                cfg,
                epoch,
                pos=pos,
                resume_batches=resume_batches if epoch == start_epoch else 0,
                ema=ema,
            )
            resume_batches = 0  # only the first resumed epoch skips
            # Validate with EMA weights (swap in → eval → swap back; the
            # in-place load keeps optimizer parameter references valid).
            if ema is not None:
                backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(ema.shadow)
            val_losses = validate(model, val_loader, device)
            if ema is not None:
                model.load_state_dict(backup)
            elapsed = time.time() - t0
            pos["best_val"] = best_val

            print(
                f"epoch {epoch}: lr={lr:.2e} "
                f"train[pol={train_losses['policy']:.4f} val={train_losses['value']:.4f} "
                f"scr={train_losses['score']:.4f} tot={train_losses['total']:.4f} "
                f"gn={train_losses.get('gn', 0.0):.2f}] "
                f"val[pol={val_losses['policy']:.4f} val={val_losses['value']:.4f} "
                f"scr={val_losses['score']:.4f} tot={val_losses['total']:.4f}] "
                f"({elapsed:.1f}s, {train_losses.get('rate', 0.0):.0f} samples/s)"
            )

            if val_losses["total"] < best_val:
                best_val = val_losses["total"]
                save_checkpoint(
                    model,
                    optimizer,
                    epoch,
                    cfg,
                    Path(cfg.checkpoint_dir) / "best.pt",
                    ema=ema,
                )
                print(
                    f"  [best] epoch {epoch}: val tot={val_losses['total']:.4f} "
                    "→ saved best.pt (carries EMA weights; export prefers EMA)",
                    flush=True,
                )

            if (epoch + 1) % cfg.checkpoint_interval == 0:
                save_checkpoint(
                    model,
                    optimizer,
                    epoch,
                    cfg,
                    Path(cfg.checkpoint_dir) / f"epoch_{epoch}.pt",
                    ema=ema,
                )
    except KeyboardInterrupt:
        # Graceful Ctrl+C (or any KeyboardInterrupt): persist the *exact*
        # current position — mid-epoch batch count included — so even a short
        # session is resumable. pos.batches_done == 0 with epoch >= 0 means
        # the epoch's training finished (interrupt hit during validation);
        # resume then restarts at the next epoch. epoch < 0 means nothing was
        # trained yet in this run.
        path = Path(cfg.checkpoint_dir) / "interrupt.pt"
        if pos["epoch"] >= 0:
            save_checkpoint(
                model,
                optimizer,
                pos["epoch"],
                cfg,
                path,
                batches_done=pos["batches_done"],
                best_val=pos["best_val"],
                ema=ema,
            )
            where = (
                f"epoch {pos['epoch']} @ batch {pos['batches_done']}"
                if pos["batches_done"] > 0
                else f"epoch {pos['epoch']} fully trained (interrupt hit during validation)"
            )
            print(
                f"\n[interrupt] Ctrl+C: saved interrupt checkpoint {path} ({where}, with optimizer state)\n"
                f"  resume: --resume {path}  (or: bash trainer/train_gpu.sh resume — picks the newest checkpoint automatically)",
                flush=True,
            )
        else:
            print(
                "\n[interrupt] Ctrl+C: no trained batch yet in this epoch — no checkpoint saved",
                flush=True,
            )
        raise

    return val_losses
