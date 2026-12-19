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

"""Training configuration (paper §4.5 + training logs baseline)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class TrainConfig:
    # Data
    data_dir: str = "data"
    max_files: int = 0  # 0 = all archives; smoke tests use 2-4
    max_npz: Optional[int] = None  # cap .npz per archive; None = all
    val_fraction: float = 0.1
    # Cap .npz read per *validation* archive (None = all). Full-data runs
    # stream ~157 GB/epoch from external storage; an uncapped val pass would
    # add ~30 GB of reads per epoch for a metric nobody acts on mid-run.
    val_max_npz: Optional[int] = None
    # ---- Data loading policy (user directive 2026-12-19) ----
    # Streaming load, release after use, mmap prefetch of upcoming data.
    # cache_dir enables the blob prefetch cache (see data/tgz.py
    # NpzBlobCache): a background thread extracts soon-to-be-consumed
    # archives into blob+index files on a fast local disk; the training
    # loop then serves members through mmap instead of re-reading the slow
    # external-disk .tgz through gzip. Consumed blobs are deleted (window
    # stays bounded); cache_keep=True retains them for later epochs.
    # None = disabled (pure streaming, the historical behaviour).
    cache_dir: Optional[str] = None
    prefetch_window: int = 2  # archives prefetched ahead per worker
    cache_keep: bool = False  # False = release each blob after use

    # Optimisation (paper §4.5)
    batch_size: int = 64
    epochs: int = 50
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    warmup_epochs: int = 5
    cosine_lr_decay: bool = True
    # "polynomial" = paper §4.1 convergence schedule eta_t = eta_0 / (1 + t)
    # (Robbins-Monro); "cosine" = legacy training-log baseline (warmup + cosine).
    lr_schedule: str = "polynomial"
    seed: int = 42
    # Global gradient-norm clip (0 = off). Insurance for multi-day runs: one
    # bad batch would otherwise poison AdamW's second-moment estimate. The
    # per-window mean norm is logged as `gn=` for monitoring.
    max_grad_norm: float = 1.0
    # Weight EMA (KataGo-style): validation and best.pt carry the EMA weights
    # (smoother, typically better than the raw trajectory). 0 = disabled.
    # Averaging window ≈ 1/(1-decay) steps (~10k steps ≈ 30 min at 0.9999
    # with the full-data batch ~1740).
    ema_decay: float = 0.9999

    # Hardware
    device: str = "cuda"
    num_workers: int = 4
    pin_memory: bool = True
    # Auto-calibrate batch_size to fill the VRAM target (GPU only), so the
    # model uses as much of the card as configured instead of a fixed guess.
    auto_batch: bool = False
    vram_target_gb: float = 20.0
    max_batch: int = 0  # 0 = no cap; >0 caps auto-calibrated batch (more steps/epoch)

    # Output
    checkpoint_dir: str = "checkpoints"
    checkpoint_interval: int = 5  # save every N epochs
    # Mid-epoch interrupt checkpoint: save interrupt.pt every N *trained*
    # batches (0 = off). Full-data epochs run for hours, so per-epoch saves
    # alone would lose an entire session on Ctrl+C/crash; with this, any
    # point in an epoch is resumable (resume replays-skips the consumed
    # batches, which costs one extra data read pass over them).
    checkpoint_batches: int = 500
    log_dir: str = "logs"
    log_interval: int = 100  # log every N batches

    # Loss weights
    w_policy: float = 1.0
    w_value: float = 1.0
    w_score: float = 1.0

    # ---- Decoupled stage (paper §4.3: independent EI pipelines per module) ----
    # "joint"   = Pipeline-1 warmup: backbone+Titans+heads trained as one model
    #             (the existing full-data runs).
    # "modules" = decoupled: load a joint checkpoint, FREEZE backbone+Titans,
    #             and train f_θ / g_φ / StyleEncoder+OpponentProxy / d_ψ through
    #             four independent optimizers with gradient-level isolation
    #             (detached trunk features; no module's gradients reach another).
    stage: str = "joint"
    # Joint checkpoint providing the frozen trunk (required when stage="modules")
    modules_from: Optional[str] = None
    # Frozen g_φ snapshot for the L_frozen stabilizer term (§3.4.2). The paper
    # updates it capability-based after each round; here it is an explicit path
    # (None = term disabled until a converged g_φ exists).
    gphi_snapshot: Optional[str] = None
    lambda_frozen: float = 0.5  # stabilizer weight (< 1 by spec)
    lambda_anchor: float = 2.5  # soft-anchor weight (paper range 2.0-3.0)

    @classmethod
    def from_args(cls, **kwargs) -> "TrainConfig":
        """Build config from keyword arguments (for CLI parsing)."""
        return cls(**kwargs)

    @classmethod
    def smoke(cls) -> "TrainConfig":
        """Tiny CPU config for pipeline verification."""
        return cls(
            data_dir="data",
            max_files=2,
            max_npz=4,
            batch_size=8,
            epochs=2,
            learning_rate=1e-2,
            warmup_epochs=0,
            cosine_lr_decay=False,
            device="cpu",
            num_workers=0,
            checkpoint_interval=1,
            log_interval=2,
        )

    def save(self, path: str | Path) -> None:
        """Save config to JSON."""
        with open(path, "w") as f:
            json.dump(self.__dict__, f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "TrainConfig":
        """Load config from JSON."""
        with open(path) as f:
            return cls(**json.load(f))
