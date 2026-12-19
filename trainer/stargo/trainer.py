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
from .i18n import T
from .losses import hybrid_value_loss, policy_kl_loss, total_loss
from .models import (
    STARGO,
    DecisionNet,
    LookaheadValue,
    ModelConfig,
    OpponentProxy,
    SearchPolicy,
    StyleEncoder,
    search_aggregates,
)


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
            T(
                f"epoch {epoch}: start (lr={lr:.2e}, batch={cfg.batch_size}, "
                f"replay-skipping {resume_batches} consumed batches — re-reading data, no training compute)",
                f"第 {epoch} 轮：开始 (lr={lr:.2e}, batch={cfg.batch_size}, "
                f"回放跳过已训练的 {resume_batches} 个 batch——只重读数据，不做训练计算)",
            ),
            flush=True,
        )
    else:
        print(
            T(
                f"epoch {epoch}: start (lr={lr:.2e}, batch={cfg.batch_size})",
                f"第 {epoch} 轮：开始 (lr={lr:.2e}, batch={cfg.batch_size})",
            ),
            flush=True,
        )
    for batch_idx, sample in enumerate(loader):
        if resume_batches and batch_idx < resume_batches:
            # Replay-skip progress: this phase re-reads and decodes the
            # already-trained prefix (tens of minutes on full data) — surface
            # it so the run is never mistaken for a hang (2026-12-19: the
            # silent skip was Ctrl+C'd twice).
            step = max(1, resume_batches // 40)
            if batch_idx and batch_idx % step == 0:
                print(
                    T(
                        f"  [skip] {batch_idx}/{resume_batches} batches "
                        f"({100.0 * batch_idx / resume_batches:.0f}%) — replaying "
                        "data, no training compute",
                        f"  [跳过] {batch_idx}/{resume_batches} 个 batch"
                        f"（{100.0 * batch_idx / resume_batches:.0f}%）——"
                        "回放数据中，不做训练计算",
                    ),
                    flush=True,
                )
            continue  # already trained before the interrupt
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
                T(
                    f"  [ckpt] saved {path} (epoch {epoch}, batch {done_abs}, "
                    f"{_human_count(samples_done)} samples)",
                    f"  [检查点] 已保存 {path}（第 {epoch} 轮，batch {done_abs}，"
                    f"{_human_count(samples_done)} 样本）",
                ),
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


def _refine_toward_target(fitting, target, upper, probe, log=None):
    """Phase-2 refinement: the largest batch whose *probed* peak fits target.

    The doubling grid is coarse — when the largest fitting probe is still
    under the VRAM target (the common case: 2048 fits at 16.1 GB of a 20 GB
    target while 4096 needs ~32 GB and OOMs), settling for ``best * 0.85``
    leaves ~25 % of the target unused (user report 2026-12-19: "显存明明很
    充裕，却判断不够"). This helper closes the gap:

    1. linear-interpolate peak(batch) from the two largest fitting probes
       (activation memory is near-linear in batch; the intercept absorbs the
       fixed model/optimizer overhead) and verify the estimate with a probe;
    2. binary-search the remaining bracket ``(best, upper)`` to a ~3 %
       tolerance, so the result is always probe-verified, never estimated.

    Args:
        fitting: ``[(batch, peak_bytes), ...]`` probes within the target, in
            increasing batch order (non-empty).
        target: peak-bytes ceiling to fill toward.
        upper: smallest batch known NOT to fit (OOM or peak > target), or
            None when the grid never hit one (nothing to refine toward).
        probe: ``probe(b) -> peak_bytes``; raises RuntimeError containing
            "out of memory" like the CUDA allocator.
        log: optional ``log(batch, peak_bytes)`` callback for probe lines.

    Returns:
        ``(best_batch, best_peak_bytes)`` — probe-verified largest fitter.
    """
    if log is None:
        def log(_b, _p):
            return None

    best, best_peak = fitting[-1]
    if upper is None or upper <= best:
        return best, best_peak

    def _try(b: int):
        try:
            peak = probe(b)
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            peak = float("inf")
        log(b, peak)
        return peak

    # 1. Linear-model estimate toward the target, verified by a real probe.
    if len(fitting) >= 2:
        (b1, p1), (b0, p0) = fitting[-1], fitting[-2]
        slope = (p1 - p0) / (b1 - b0)
        if slope > 0:
            intercept = p1 - slope * b1
            b_est = max(best + 1, min(int((target - intercept) / slope), upper - 1))
            peak = _try(b_est)
            if peak <= target:
                best, best_peak = b_est, peak
            else:
                upper = b_est

    # 2. Binary search the bracket; `lo` only ever moves onto probe-verified
    #    fitters, so the result never exceeds the true maximum.
    lo, hi, lo_peak = best, upper, best_peak
    while hi - lo > max(8, lo // 32):
        mid = (lo + hi) // 2
        peak = _try(mid)
        if peak <= target:
            lo, lo_peak = mid, peak
        else:
            hi = mid
    return lo, lo_peak


def calibrate_batch_size(
    model: nn.Module, mc: ModelConfig, cfg: TrainConfig, device: str
) -> int:
    """Find the largest batch size that fits the VRAM target via probe runs.

    Two-phase search (2026-12-19 fix — the old single doubling grid stopped
    at the first OOM and applied 0.85 to the last fitting probe, leaving ~25 %
    of the 20 GB target unused even with plenty of VRAM free):

    * Phase 1 — doubling from 16: each probe does a real
      forward+backward+optimizer step on dummy data (so AdamW state
      allocations count too), measures peak CUDA memory, and records the
      first size that exceeds the target or OOMs as the bracket's upper end.
    * Phase 2 — refine toward the target (``_refine_toward_target``): linear
      interpolation + probe-verified binary search finds the *actual* largest
      fitter instead of a grid artifact.

    The final size applies a 0.95 safety factor (fragmentation margin over
    long runs; the probe already verified the fit against the target).
    GPU-only; other devices return the configured size.
    """
    if device != "cuda" or not torch.cuda.is_available():
        return cfg.batch_size

    free, _total = torch.cuda.mem_get_info()
    target = min(int(cfg.vram_target_gb * 2**30), int(free * 0.92))
    print(
        T(
            f"[auto-batch] free VRAM {free / 2**30:.1f}GB, target {target / 2**30:.1f}GB "
            f"(cfg {cfg.vram_target_gb:.0f}GB)",
            f"[自动批大小] 空闲显存 {free / 2**30:.1f}GB，目标 {target / 2**30:.1f}GB "
            f"(配置 {cfg.vram_target_gb:.0f}GB)",
        ),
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

    def log_probe(b: int, peak: float) -> None:
        print(
            T(
                f"[auto-batch] refine probe {b}: peak {peak / 2**30:.1f}GB "
                f"({'fits' if peak <= target else 'exceeds'} the target)",
                f"[自动批大小] 精调探测 {b}：峰值 {peak / 2**30:.1f}GB"
                f"（{'未超' if peak <= target else '超过'}目标）",
            ),
            flush=True,
        )

    # ---- Phase 1: doubling grid ----
    fitting: list = []  # (batch, peak) probes within the target
    upper: Optional[int] = None  # smallest size known not to fit
    b = 16
    while b <= 1 << 20:  # sanity guard; the target/OOM always binds far earlier
        try:
            peak = probe(b)
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            print(
                T(f"[auto-batch] OOM at batch {b}, doubling grid done",
                  f"[自动批大小] batch {b} 显存不足（OOM），倍增探测结束"),
                flush=True,
            )
            upper = b
            break
        print(
            T(f"[auto-batch] batch {b}: peak {peak / 2**30:.1f}GB",
              f"[自动批大小] batch {b}：峰值显存 {peak / 2**30:.1f}GB"),
            flush=True,
        )
        if peak > target:
            upper = b
            break
        fitting.append((b, peak))
        b *= 2

    if not fitting:
        raise RuntimeError(
            f"cannot fit even batch 16 within the {target / 2**30:.1f}GB VRAM target; "
            "free GPU memory or lower --vram-target-gb"
        )

    # ---- Phase 2: refine toward the target (probe-verified) ----
    best, _best_peak = _refine_toward_target(fitting, target, upper, probe, log=log_probe)
    final = max(8, int(best * 0.95))
    if cfg.max_batch > 0 and final > cfg.max_batch:
        # Filling VRAM with batch size trades away optimizer steps: huge
        # batches give few steps/epoch on small data slices, which plateaus
        # the loss. --max-batch caps it when step count matters more than VRAM.
        print(
            T(
                f"[auto-batch] capping {final} -> {cfg.max_batch} (--max-batch); "
                "more optimizer steps per epoch, less VRAM used",
                f"[自动批大小] 上限 {final} -> {cfg.max_batch}（--max-batch）；"
                "每轮优化器步数更多，占用显存更少",
            ),
            flush=True,
        )
        final = cfg.max_batch
    torch.cuda.empty_cache()
    print(
        T(
            f"[auto-batch] chosen batch_size={final} (refined toward the "
            f"{target / 2**30:.1f}GB target; largest probe-verified fit {best}, "
            f"safety 0.95)",
            f"[自动批大小] 选定 batch_size={final}（向 {target / 2**30:.1f}GB 目标精调；"
            f"探测验证的最大可容纳值 {best}，安全系数 0.95）",
        ),
        flush=True,
    )
    return final


def train(
    cfg: TrainConfig,
    resume_from: Optional[str] = None,
    model_cfg: Optional[ModelConfig] = None,
) -> dict[str, float]:
    """Full training run. Returns final validation loss breakdown.

    ``cfg.stage`` selects the pipeline (paper §4.3):
      * ``"joint"``   — Pipeline-1 warmup: backbone+Titans+heads as one model
      * ``"modules"`` — decoupled: frozen trunk + four independent EI pipelines
    """
    if cfg.stage == "modules":
        return train_decoupled(cfg, resume_from=resume_from, model_cfg=model_cfg)

    device = cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu"
    print(T(f"device: {device}", f"设备：{device}"))

    if device == "cuda" and torch.cuda.is_available():
        # TF32 tensor-core path (Ampere+, e.g. RTX 5090): large matmul/conv
        # throughput gain at negligible accuracy cost — the fp32-training
        # analogue of KataGo's fp16 net compute.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        print(T("[gpu] TF32 enabled (matmul + cudnn, float32 matmul precision 'high')",
                "[gpu] 已启用 TF32（matmul + cudnn，float32 矩阵精度 'high'）"))

    # Model (built before the DataLoader so VRAM auto-calibration can resize
    # the batch before workers are spawned).
    mc = model_cfg if model_cfg is not None else ModelConfig()
    model = STARGO(mc).to(device)
    print(T(f"model params: {sum(p.numel() for p in model.parameters()):,}",
            f"模型参数量：{sum(p.numel() for p in model.parameters()):,}"))

    if cfg.auto_batch:
        cfg.batch_size = calibrate_batch_size(model, mc, cfg, device)

    # Replay-skip budget (samples) for a mid-epoch resume — the dataset marks
    # the already-trained prefix so the skip phase is cheap, not a full data
    # replay (fast path; user report 2026-12-19 "第一加载太慢"). KataGo
    # reference (python/train.py): the checkpoint persists exact progress
    # counters and a resumed run never re-consumes trained data; STARGO's
    # skip is sample-exact (the dataset counts real samples, batch-aware per
    # worker) — no estimates, no over-skipping untrained data.
    # Metadata-only probe (weights are loaded again by the resume block below;
    # this read touches only the small dict fields).
    resume_skip_samples = 0
    resume_saved_bs = 0
    if resume_from and Path(resume_from).is_file():
        try:
            _ck_meta = torch.load(resume_from, map_location="cpu", weights_only=True)
            if isinstance(_ck_meta, dict) and _ck_meta.get("batches_done", 0) > 0:
                _saved_bs = (_ck_meta.get("config") or {}).get("batch_size")
                if _saved_bs:
                    resume_skip_samples = _saved_bs * _ck_meta["batches_done"]
                    resume_saved_bs = int(_saved_bs)
            del _ck_meta
        except Exception:
            resume_skip_samples = 0  # unreadable → the resume block reports it

    # Data
    train_ds, val_ds = build_datasets(
        cfg.data_dir,
        val_fraction=cfg.val_fraction,
        max_files=cfg.max_files,
        max_npz=cfg.max_npz,
        val_max_npz=cfg.val_max_npz,
        cache_dir=cfg.cache_dir,
        prefetch_window=cfg.prefetch_window,
        cache_keep=cfg.cache_keep,
        resume_skip_samples=resume_skip_samples,
        resume_saved_batch_size=resume_saved_bs,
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
            T(
                f"[ema] decay={cfg.ema_decay} enabled "
                "(validation and best.pt use EMA weights; window ≈ "
                f"{int(1 / (1 - cfg.ema_decay))} steps)",
                f"[ema] 已启用 decay={cfg.ema_decay}"
                "（验证与 best.pt 使用 EMA 权重；平均窗口 ≈ "
                f"{int(1 / (1 - cfg.ema_decay))} 步）",
            ),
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
            # the batches already trained.
            start_epoch = ckpt["epoch"]
            if resume_skip_samples > 0:
                # Fast path (KataGo-style exact progress counters): the
                # dataset skips the trained prefix sample-exactly (batch-aware
                # per-worker split, member-level skip without decoding), so
                # train_epoch needs no DataLoader-level replay loop.
                resume_batches = 0
                print(
                    T(
                        f"[resume] dataset-level exact skip: {resume_skip_samples:,} samples "
                        f"(≈{batches_done} batches @ saved bs) already trained — skipped at the "
                        f"data layer, no replay loop",
                        f"[恢复] 数据集级精确跳过：已训练 {resume_skip_samples:,} 个样本"
                        f"（≈{batches_done} 个 batch，按检查点 batch 大小）——在数据层跳过，"
                        f"无需回放循环",
                    ),
                    flush=True,
                )
            else:
                resume_batches = batches_done
                # Batch-size guard: auto-batch may pick a different size on a
                # later run (different free VRAM). The skip counter is in
                # *current* batch units, so convert through the sample count
                # recorded in the checkpoint's config to keep the replay
                # position aligned. (Fallback path — only when the checkpoint
                # carries no usable batch size.)
                saved_bs = (ckpt.get("config") or {}).get("batch_size")
                if saved_bs and saved_bs != cfg.batch_size:
                    aligned = int(saved_bs * resume_batches / cfg.batch_size)
                    print(
                        T(
                            f"[resume] batch size changed ({saved_bs} -> {cfg.batch_size}); "
                            f"skip converted by samples: {resume_batches} -> {aligned} batches "
                            f"(≈{saved_bs * resume_batches:,} samples already trained)",
                            f"[恢复] batch 大小变化（{saved_bs} -> {cfg.batch_size}）；"
                            f"按样本数换算跳过位置：{resume_batches} -> {aligned} 个 batch"
                            f"（已训练约 {saved_bs * resume_batches:,} 个样本）",
                        ),
                        flush=True,
                    )
                    resume_batches = aligned
        else:
            start_epoch = ckpt["epoch"] + 1
        best_val = ckpt.get("best_val", float("inf"))
        if resume_batches:
            print(
                T(
                    f"resumed from epoch {start_epoch} @ {resume_batches} batches "
                    f"(best_val={best_val:.4f})",
                    f"已从第 {start_epoch} 轮 @ {resume_batches} 个 batch 处恢复 "
                    f"(best_val={best_val:.4f})",
                )
            )
        else:
            print(
                T(
                    f"resumed from epoch {start_epoch} (best_val={best_val:.4f})",
                    f"已从第 {start_epoch} 轮恢复 (best_val={best_val:.4f})",
                )
            )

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
                    T(
                        f"  [best] epoch {epoch}: val tot={val_losses['total']:.4f} "
                        "→ saved best.pt (carries EMA weights; the play-ready "
                        "inference file auto-exports during the modules stage)",
                        f"  [最佳] 第 {epoch} 轮：验证 tot={val_losses['total']:.4f} "
                        "→ 已保存 best.pt（携带 EMA 权重；可对弈的推理文件将在 "
                        "modules 阶段自动导出）",
                    ),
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
                T(
                    f"epoch {pos['epoch']} @ batch {pos['batches_done']}",
                    f"第 {pos['epoch']} 轮 @ batch {pos['batches_done']}",
                )
                if pos["batches_done"] > 0
                else T(
                    f"epoch {pos['epoch']} fully trained (interrupt hit during validation)",
                    f"第 {pos['epoch']} 轮已训练完（中断发生在验证阶段）",
                )
            )
            print(
                T(
                    f"\n[interrupt] Ctrl+C: saved interrupt checkpoint {path} ({where}, with optimizer state)\n"
                    f"  resume: --resume {path}  (or: bash trainer/train_gpu.sh resume — picks the newest checkpoint automatically)",
                    f"\n[中断] Ctrl+C：已保存中断检查点 {path}（{where}，含优化器状态）\n"
                    f"  恢复：--resume {path}  （或：bash trainer/train_gpu.sh resume——自动选最新检查点）",
                ),
                flush=True,
            )
        else:
            print(
                T(
                    "\n[interrupt] Ctrl+C: no trained batch yet in this epoch — no checkpoint saved",
                    "\n[中断] Ctrl+C：本轮还没有训练过任何 batch——未保存检查点",
                ),
                flush=True,
            )
        raise

    return val_losses


# ---------------------------------------------------------------------------
# Decoupled training — paper §4.3, Pipelines 2/3/3a/3b/4.
#
# The joint (warmup) checkpoint provides the FROZEN trunk (backbone+Titans,
# Pipeline 1). Four independent EI pipelines then train on detached trunk
# features with gradient-level isolation (§4.1: "no module's gradients flow
# into another" — structurally guaranteed here: disjoint parameter sets, one
# backward over the sum of four independent graphs):
#
#   Pipeline 2  f_θ  SearchPolicy     KL(C0 visit distribution)
#   Pipeline 3  g_φ  LookaheadValue   hybrid: outcome + λ_frozen·frozen + λ_anchor·anchor
#   Pipeline 3a style StyleEncoder+OpponentProxy  KL(C1) + 0.25·MSE(v_proxy, -value)
#   Pipeline 4  d_ψ  DecisionNet      KL(C0) over the aggregated decision input
#
# Known data limitations (documented deviations):
#   * the 128-dim tree-state vector is zero-filled (npz carries no MCTS tree
#     state; the Rust runtime fills it from the live tree);
#   * L_frozen needs a converged g_φ snapshot (--gphi-snapshot); disabled
#     until one exists;
#   * L_anchor uses valueTargetsNCHW C4 (final area margin) as the soft
#     Rule-Engine-style anchor — ladder/life-and-death anchors are not
#     expressible in the npz data;
#   * the style encoder sees the V7 five-move history (up to 3 opponent
#     moves), not the paper's N=20-30 (data constraint);
#   * d_ψ decision-flip labels (deeper-search flips) need live MCTS — the
#     pipeline trains on the C0 visit distribution instead.
# ---------------------------------------------------------------------------


def validate_joint_checkpoint(path: Optional[str], mc: ModelConfig, device: str):
    """Validate and load the frozen trunk — the ONE coupling point of the
    decoupled stage (paper §4.3).

    Every module pipeline (f_θ / g_φ / style+proxy / d_ψ) trains on top of a
    trained Pipeline-1 (joint) backbone+Titans, so this checkpoint must exist
    and be valid BEFORE any module training starts. Checks, in order — each
    fails fast with an actionable message:

      1. the path is set and the file exists;
      2. it loads as a torch checkpoint;
      3. it is NOT a modules-stage checkpoint (those are decoupled-stage
         OUTPUTS; the trunk source must be a joint/Pipeline-1 checkpoint);
      4. it carries ``model_state_dict`` or ``ema_state_dict`` (EMA preferred);
      5. the weights match the model contract (strict ``load_state_dict``:
         key set + tensor shapes).

    Returns ``(trunk, ckpt)`` with the trunk frozen (``eval()`` + gradients
    off), ready to feed detached features to the module pipelines.
    """
    if not path:
        raise SystemExit(
            T(
                "--stage modules requires --modules-from <joint checkpoint path>: the frozen "
                "trunk (Pipeline-1 output) is the single coupling point every module pipeline "
                "trains on",
                "--stage modules 需要 --modules-from <joint 检查点路径>：冻结主干"
                "（Pipeline-1 的产物）是每个模块管线训练所依赖的唯一耦合点",
            )
        )
    p = Path(path)
    if not p.is_file():
        raise SystemExit(
            T(
                f"frozen trunk checkpoint not found: {p} — pass an existing joint-stage "
                "checkpoint (best.pt / interrupt.pt from the --stage joint run)",
                f"找不到冻结主干检查点：{p} —— 请传入一个已存在的 joint 阶段检查点"
                "（--stage joint 运行产出的 best.pt / interrupt.pt）",
            )
        )
    try:
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
    except Exception as e:  # unreadable / not a torch checkpoint
        raise SystemExit(
            T(
                f"frozen trunk checkpoint {p} is not a readable torch checkpoint: {e}",
                f"冻结主干检查点 {p} 不是可读的 torch 检查点：{e}",
            )
        )
    if not isinstance(ckpt, dict):
        raise SystemExit(
            T(
                f"frozen trunk checkpoint {p}: expected a dict, got {type(ckpt).__name__}",
                f"冻结主干检查点 {p}：应为 dict，实际为 {type(ckpt).__name__}",
            )
        )
    if ckpt.get("stage") == "modules":
        raise SystemExit(
            T(
                f"{p}: this is a modules-stage checkpoint (a decoupled-stage OUTPUT). "
                "--modules-from needs the joint-stage (Pipeline-1) checkpoint that "
                "provides the frozen trunk",
                f"{p}：这是 modules 阶段检查点（解耦阶段的产物）。"
                "--modules-from 需要的是提供冻结主干的 joint 阶段（Pipeline-1）检查点",
            )
        )
    weights = ckpt.get("ema_state_dict") or ckpt.get("model_state_dict")
    if weights is None:
        raise SystemExit(
            T(
                f"{p}: no model_state_dict/ema_state_dict found — not a joint checkpoint",
                f"{p}：未找到 model_state_dict/ema_state_dict——不是 joint 检查点",
            )
        )
    trunk = STARGO(mc).to(device)
    try:
        trunk.load_state_dict(weights)  # strict: key set + shapes must match the contract
    except RuntimeError as e:
        raise SystemExit(
            T(
                f"{p}: weights do not match the model contract (variant mismatch?): {e}",
                f"{p}：权重与模型契约不匹配（variant 不一致？）：{e}",
            )
        )
    trunk.eval()
    for prm in trunk.parameters():
        prm.requires_grad_(False)
    src = "EMA" if ckpt.get("ema_state_dict") is not None else "raw"
    print(
        T(
            f"[trunk] validated + frozen backbone+Titans from {p} "
            f"({src} weights, epoch {ckpt.get('epoch')}, batches_done {ckpt.get('batches_done', 0)})",
            f"[主干] 已从 {p} 校验并冻结 backbone+Titans"
            f"（{src} 权重，epoch {ckpt.get('epoch')}，batches_done {ckpt.get('batches_done', 0)}）",
        )
    )
    return trunk, ckpt


def _load_frozen_trunk(cfg: TrainConfig, mc: ModelConfig, device: str):
    """Load the joint checkpoint and freeze backbone+Titans (Pipeline 1 output).

    Thin wrapper over :func:`validate_joint_checkpoint` (the strict pre-flight
    every decoupled run goes through). Returns ``(trunk, ckpt)``.
    """
    return validate_joint_checkpoint(cfg.modules_from, mc, device)


def _build_modules(mc: ModelConfig, device: str) -> dict[str, nn.Module]:
    mods = {
        "f_theta": SearchPolicy(mc),
        "style_encoder": StyleEncoder(mc),
        "opponent_proxy": OpponentProxy(mc),
        "g_phi": LookaheadValue(mc),
        "d_psi": DecisionNet(mc),
    }
    for name, m in mods.items():
        n = sum(p.numel() for p in m.parameters())
        print(T(f"[modules] {name}: {n:,} params", f"[模块] {name}：{n:,} 参数"))
    return {k: v.to(device) for k, v in mods.items()}


def _save_modules_checkpoint(
    cfg: TrainConfig,
    mods: dict[str, nn.Module],
    optimizers: dict[str, torch.optim.Optimizer],
    epoch: int,
    batches_done: int,
    best_val: float,
    trunk_meta: dict,
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "stage": "modules",
            "epoch": epoch,
            "batches_done": batches_done,
            "best_val": best_val,
            "trunk_source": trunk_meta.get("path"),
            "trunk_epoch": trunk_meta.get("epoch"),
            **{name: m.state_dict() for name, m in mods.items()},
            "optimizers": {name: opt.state_dict() for name, opt in optimizers.items()},
            "config": cfg.__dict__,
        },
        path,
    )


def _auto_export_inference(cfg: TrainConfig, mc: ModelConfig, modules_path: Path) -> None:
    """Refresh the play-ready decoupled-v2 inference file automatically.

    User directive (2026-12-19): "你现在的模型想要使用我还得导出，不好，做
    自动导出" — the training run itself regenerates
    ``<checkpoint_dir>/stargo_inference.safetensors`` after every best
    update, so no manual ``export_inference.py`` step is needed before
    playing (engine ``--gtp --inference-weights ...``).

    Best-effort by design: any export failure (missing joint checkpoint,
    schema mismatch) prints a warning and never kills training. The CLI
    ``export_inference.py`` remains the manual fallback. Runs on CPU (its
    own model instance) — no VRAM impact on the training run.
    """
    joint_path = cfg.modules_from
    if not joint_path or not Path(joint_path).is_file():
        print(
            T(
                f"[auto-export] skipped: joint checkpoint not found ({joint_path})",
                f"[自动导出] 已跳过：找不到 joint 检查点（{joint_path}）",
            ),
            flush=True,
        )
        return
    try:
        import export_inference  # trainer/ root — on sys.path for both CLIs

        out = Path(cfg.checkpoint_dir) / "stargo_inference.safetensors"
        export_inference.export_decoupled(joint_path, modules_path, out, mc)
        print(
            T(
                f"[auto-export] {out} refreshed — play-ready "
                f"(engine: --gtp --inference-weights {out})",
                f"[自动导出] 已刷新 {out}——可直接对弈 "
                f"(engine: --gtp --inference-weights {out})",
            ),
            flush=True,
        )
    except Exception as e:
        print(
            T(
                f"[auto-export] FAILED ({e}); run export_inference.py manually if needed",
                f"[自动导出] 失败（{e}）；如需要请手动运行 export_inference.py",
            ),
            flush=True,
        )


# The four decoupled EI pipelines (paper §4.3), in canonical order. The
# optimizer/checkpoint keys match these names.
PIPELINE_ORDER = ("f_theta", "g_phi", "style_proxy", "d_psi")


def train_decoupled(
    cfg: TrainConfig,
    resume_from: Optional[str] = None,
    model_cfg: Optional[ModelConfig] = None,
    only: Optional[set] = None,
) -> dict[str, float]:
    """Decoupled stage: four independent EI pipelines on the frozen trunk.

    ``only`` restricts training to a subset of ``PIPELINE_ORDER`` (the guided
    master script `train_modules.py` uses it for per-module selection): the
    unselected pipelines keep their loaded weights — their losses are still
    computed and reported, but excluded from the backward graph and their
    optimizers never step. ``None`` = all four (the default, full EI round).
    """
    active = set(only) if only else set(PIPELINE_ORDER)
    unknown = active - set(PIPELINE_ORDER)
    if unknown:
        raise SystemExit(
            T(
                f"unknown pipeline(s) {sorted(unknown)}; choose from {list(PIPELINE_ORDER)}",
                f"未知管线 {sorted(unknown)}；请从 {list(PIPELINE_ORDER)} 中选择",
            )
        )
    if not active:
        raise SystemExit(T("no pipeline selected", "未选择任何管线"))
    print(
        T(
            "[pipelines] active EI pipelines: "
            + ", ".join(k for k in PIPELINE_ORDER if k in active)
            + ("" if only is None else " (restricted selection)"),
            "[管线] 启用的 EI 管线："
            + ", ".join(k for k in PIPELINE_ORDER if k in active)
            + ("" if only is None else "（受限选择）"),
        )
    )

    device = cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu"
    print(T(f"device: {device}", f"设备：{device}"))
    if device == "cuda" and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        print(T("[gpu] TF32 enabled (matmul + cudnn, float32 matmul precision 'high')",
                "[gpu] 已启用 TF32（matmul + cudnn，float32 矩阵精度 'high'）"))

    mc = model_cfg if model_cfg is not None else ModelConfig()
    trunk, trunk_ckpt = _load_frozen_trunk(cfg, mc, device)
    trunk_meta = {"path": cfg.modules_from, "epoch": trunk_ckpt.get("epoch")}
    mods = _build_modules(mc, device)

    # Optional frozen g_φ snapshot (L_frozen stabilizer, §3.4.2).
    frozen_g = None
    if cfg.gphi_snapshot:
        snap_path = Path(cfg.gphi_snapshot)
        if not snap_path.is_file():
            raise SystemExit(
                T(
                    f"--gphi-snapshot checkpoint not found: {snap_path}",
                    f"找不到 --gphi-snapshot 检查点：{snap_path}",
                )
            )
        snap = torch.load(snap_path, map_location="cpu", weights_only=False)
        frozen_g = LookaheadValue(mc).to(device)
        frozen_g.load_state_dict(snap.get("g_phi", snap))
        frozen_g.eval()
        for p in frozen_g.parameters():
            p.requires_grad_(False)
        print(
            T(
                f"[g_phi] frozen snapshot loaded from {snap_path} (λ_frozen={cfg.lambda_frozen})",
                f"[g_phi] 已从 {snap_path} 加载冻结快照（λ_frozen={cfg.lambda_frozen}）",
            )
        )
    else:
        print(
            T(
                "[g_phi] no --gphi-snapshot: L_frozen term disabled until a converged g_φ exists",
                "[g_phi] 未提供 --gphi-snapshot：在出现收敛的 g_φ 之前，L_frozen 项保持禁用",
            )
        )

    # Four independent optimizers (Pipeline isolation).
    optimizers = {
        "f_theta": torch.optim.AdamW(mods["f_theta"].parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay),
        "style_proxy": torch.optim.AdamW(
            list(mods["style_encoder"].parameters()) + list(mods["opponent_proxy"].parameters()),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        ),
        "g_phi": torch.optim.AdamW(mods["g_phi"].parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay),
        "d_psi": torch.optim.AdamW(mods["d_psi"].parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay),
    }

    # Replay-skip budget (samples) for a mid-epoch modules resume — same
    # exact dataset-level fast path as the joint stage (KataGo-style progress
    # counters; metadata-only probe, weights are loaded again by the resume
    # block below).
    resume_skip_samples = 0
    resume_saved_bs = 0
    if resume_from and Path(resume_from).is_file():
        try:
            _ck_meta = torch.load(resume_from, map_location="cpu", weights_only=True)
            if isinstance(_ck_meta, dict) and _ck_meta.get("batches_done", 0) > 0:
                _saved_bs = (_ck_meta.get("config") or {}).get("batch_size")
                if _saved_bs:
                    resume_skip_samples = _saved_bs * _ck_meta["batches_done"]
                    resume_saved_bs = int(_saved_bs)
            del _ck_meta
        except Exception:
            resume_skip_samples = 0

    train_ds, val_ds = build_datasets(
        cfg.data_dir,
        val_fraction=cfg.val_fraction,
        max_files=cfg.max_files,
        max_npz=cfg.max_npz,
        val_max_npz=cfg.val_max_npz,
        cache_dir=cfg.cache_dir,
        prefetch_window=cfg.prefetch_window,
        cache_keep=cfg.cache_keep,
        resume_skip_samples=resume_skip_samples,
        resume_saved_batch_size=resume_saved_bs,
    )
    common_loader: dict = {}
    if cfg.num_workers > 0:
        common_loader = dict(persistent_workers=True, prefetch_factor=4 if cfg.num_workers <= 8 else 2)
    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=cfg.pin_memory and device == "cuda", **common_loader,
    )
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=min(cfg.num_workers, 4))

    start_epoch, resume_batches, best_val = 0, 0, float("inf")
    if resume_from:
        ck = torch.load(resume_from, map_location="cpu", weights_only=False)
        if ck.get("stage") != "modules":
            raise SystemExit(
                T(
                    f"{resume_from}: not a modules-stage checkpoint (stage={ck.get('stage')!r})",
                    f"{resume_from}：不是 modules 阶段检查点（stage={ck.get('stage')!r}）",
                )
            )
        for name in mods:
            mods[name].load_state_dict(ck[name])
        for name, opt in optimizers.items():
            if name in ck.get("optimizers", {}):
                opt.load_state_dict(ck["optimizers"][name])
        best_val = ck.get("best_val", float("inf"))
        if ck.get("batches_done", 0) > 0:
            start_epoch = ck["epoch"]
            if resume_skip_samples > 0:
                # Fast path (same as the joint resume): the dataset skips the
                # trained prefix sample-exactly (batch-aware per-worker split,
                # member-level skip without decoding) — no replay loop needed.
                resume_batches = 0
                print(
                    T(
                        f"[resume] dataset-level exact skip: {resume_skip_samples:,} samples "
                        f"(≈{ck['batches_done']} batches @ saved bs) already trained — skipped "
                        f"at the data layer, no replay loop",
                        f"[恢复] 数据集级精确跳过：已训练 {resume_skip_samples:,} 个样本"
                        f"（≈{ck['batches_done']} 个 batch，按检查点 batch 大小）——在数据层跳过，"
                        f"无需回放循环",
                    ),
                    flush=True,
                )
            else:
                resume_batches = ck["batches_done"]
                # Batch-size guard fallback (same as the joint resume path):
                # convert the skip through the sample count when the batch
                # size changed. Only used when the checkpoint carries no
                # usable batch size.
                saved_bs = (ck.get("config") or {}).get("batch_size")
                if saved_bs and saved_bs != cfg.batch_size:
                    aligned = int(saved_bs * resume_batches / cfg.batch_size)
                    print(
                        T(
                            f"[resume] batch size changed ({saved_bs} -> {cfg.batch_size}); "
                            f"skip converted by samples: {resume_batches} -> {aligned} batches",
                            f"[恢复] batch 大小变化（{saved_bs} -> {cfg.batch_size}）；"
                            f"按样本数换算跳过位置：{resume_batches} -> {aligned} 个 batch",
                        ),
                        flush=True,
                    )
                    resume_batches = aligned
        else:
            start_epoch = ck.get("epoch", 0) + 1
        print(
            T(
                f"[resume] modules from {resume_from}: epoch {start_epoch}, skip {resume_batches} batches, best_val {best_val:.4f}",
                f"[恢复] 模块训练自 {resume_from}：epoch {start_epoch}，跳过 {resume_batches} 个 batch，best_val {best_val:.4f}",
            )
        )

    pos = {"epoch": start_epoch - 1, "batches_done": 0, "best_val": best_val}
    tree_dim = mc.tree_state_dim
    val_losses: dict[str, float] = {}

    def forward_batch(sample: dict):
        """One batch through the frozen trunk + the four pipelines.

        Returns (total_loss, per-pipeline loss breakdown). The four graphs
        are disjoint (trunk under no_grad, d_ψ aggregates detached), so a
        single backward() keeps every pipeline's gradients inside its own
        parameters — gradient-level isolation by construction.
        """
        planes = sample["input"].to(device, non_blocking=True)
        b = planes.shape[0]
        with torch.no_grad():
            f_final = trunk.titans(trunk.backbone(planes))
        tree = torch.zeros(b, tree_dim, device=device)

        c0 = sample["policy_target"].to(device, non_blocking=True)
        c1 = sample["policy_target_next"].to(device, non_blocking=True)
        v_tgt = sample["value_target"].to(device, non_blocking=True)
        a_tgt = sample["anchor_target"].to(device, non_blocking=True)
        a_mask = sample["anchor_mask"].to(device, non_blocking=True)

        logits_f = mods["f_theta"](f_final, tree)
        l_f = policy_kl_loss(logits_f, c0)

        v_g = mods["g_phi"](f_final)
        with torch.no_grad():
            frozen_v = frozen_g(f_final) if frozen_g is not None else None
        use_anchor = a_mask.sum() > 0
        l_g, g_parts = hybrid_value_loss(
            v_g, v_tgt,
            frozen_target=frozen_v,
            anchor_target=a_tgt if bool(use_anchor) else None,
            anchor_mask=a_mask,
            lambda_frozen=cfg.lambda_frozen,
            lambda_anchor=cfg.lambda_anchor,
        )

        z = mods["style_encoder"](planes)
        pi_p, v_p = mods["opponent_proxy"](f_final, z)
        l_s = policy_kl_loss(pi_p, c1) + 0.25 * nn.functional.mse_loss(v_p, -v_tgt)

        agg = search_aggregates(torch.softmax(logits_f, dim=-1), v_g)
        logits_d = mods["d_psi"](f_final, tree, agg)
        l_d = policy_kl_loss(logits_d, c0)

        # l_g is already the λ-weighted total tensor (outcome + frozen + anchor).
        # `only` restricts the backward graph to the selected pipelines; the
        # unselected losses are still reported (monitoring) but contribute
        # nothing to the gradient.
        terms = {"f_theta": l_f, "g_phi": l_g, "style_proxy": l_s, "d_psi": l_d}
        total = sum((terms[k] for k in PIPELINE_ORDER if k in active), start=0.0)
        parts = {
            "f_theta": l_f.item(),
            "g_outcome": g_parts["outcome"],
            "g_frozen": g_parts["frozen"],
            "g_anchor": g_parts["anchor"],
            "g_total": g_parts["total"],
            "proxy": l_s.item(),
            "d_psi": l_d.item(),
            "total": float(total.item()),
        }
        return total, parts

    try:
        for epoch in range(start_epoch, cfg.epochs):
            lr = get_lr(epoch, cfg)
            for opt in optimizers.values():
                for group in opt.param_groups:
                    group["lr"] = lr
            print(
                T(
                    f"epoch {epoch}: start (lr={lr:.2e}, batch={cfg.batch_size}, "
                    f"replay-skipping {resume_batches} consumed batches — re-reading data, no training compute)"
                    if resume_batches
                    else f"epoch {epoch}: start (lr={lr:.2e}, batch={cfg.batch_size})",
                    f"第 {epoch} 轮：开始 (lr={lr:.2e}, batch={cfg.batch_size}, "
                    f"回放跳过已训练的 {resume_batches} 个 batch——只重读数据，不做训练计算)"
                    if resume_batches
                    else f"第 {epoch} 轮：开始 (lr={lr:.2e}, batch={cfg.batch_size})",
                ),
                flush=True,
            )
            win: dict[str, float] = {}
            win_n = 0
            seen = 0
            t0 = time.time()
            count = 0
            done_abs = resume_batches
            for batch_idx, sample in enumerate(train_loader):
                if resume_batches and batch_idx < resume_batches:
                    # Replay-skip progress (same rationale as the joint loop).
                    step = max(1, resume_batches // 40)
                    if batch_idx and batch_idx % step == 0:
                        print(
                            T(
                                f"  [skip] {batch_idx}/{resume_batches} batches "
                                f"({100.0 * batch_idx / resume_batches:.0f}%) — replaying "
                                "data, no training compute",
                                f"  [跳过] {batch_idx}/{resume_batches} 个 batch"
                                f"（{100.0 * batch_idx / resume_batches:.0f}%）——"
                                "回放数据中，不做训练计算",
                            ),
                            flush=True,
                        )
                    continue
                total, parts = forward_batch(sample)
                for name in PIPELINE_ORDER:
                    if name in active:
                        optimizers[name].zero_grad(set_to_none=True)
                total.backward()
                if cfg.max_grad_norm > 0:
                    for name in PIPELINE_ORDER:
                        if name in active:
                            torch.nn.utils.clip_grad_norm_(
                                [
                                    p
                                    for group in optimizers[name].param_groups
                                    for p in group["params"]
                                ],
                                cfg.max_grad_norm,
                            )
                for name in PIPELINE_ORDER:
                    if name in active:
                        optimizers[name].step()
                count += 1
                seen += sample["input"].shape[0]
                done_abs = resume_batches + count
                pos["epoch"] = epoch
                pos["batches_done"] = done_abs
                for k, v in parts.items():
                    win[k] = win.get(k, 0.0) + v
                win_n += 1
                if win_n >= cfg.log_interval or (count == 1):
                    w = win_n
                    rate = seen / max(time.time() - t0, 1e-9)
                    vram = f", vram {torch.cuda.memory_allocated() / 1e9:.1f}GB" if device == "cuda" else ""
                    print(
                        f"epoch {epoch} batch {done_abs}: "
                        f"fθ={win['f_theta'] / w:.3f} "
                        f"g(out={win['g_outcome'] / w:.3f},fr={win['g_frozen'] / w:.3f},an={win['g_anchor'] / w:.3f}) "
                        f"proxy={win['proxy'] / w:.3f} dψ={win['d_psi'] / w:.3f} tot={win['total'] / w:.3f} "
                        f"| {rate:.0f} samples/s, {_human_count(seen)} seen, {time.time() - t0:.0f}s{vram}",
                        flush=True,
                    )
                    win = {}
                    win_n = 0
                if cfg.checkpoint_batches > 0 and count % cfg.checkpoint_batches == 0:
                    _save_modules_checkpoint(
                        cfg, mods, optimizers, epoch, done_abs, pos["best_val"], trunk_meta,
                        Path(cfg.checkpoint_dir) / "modules.pt",
                    )
                    print(
                        T(
                            f"  [ckpt] saved modules.pt (epoch {epoch}, batch {done_abs}, {_human_count(seen)} samples)",
                            f"  [检查点] 已保存 modules.pt（epoch {epoch}，batch {done_abs}，{_human_count(seen)} 样本）",
                        ),
                        flush=True,
                    )
                resume_batches = 0  # only the first epoch replays

            # --- validation (no_grad, all four pipelines) ---
            vloss: dict[str, float] = {}
            vcount = 0
            with torch.no_grad():
                for sample in val_loader:
                    _, parts = forward_batch(sample)
                    for k, v in parts.items():
                        vloss[k] = vloss.get(k, 0.0) + v
                    vcount += 1
            vloss = {k: v / max(vcount, 1) for k, v in vloss.items()}
            val_losses = vloss
            elapsed = time.time() - t0
            rate = seen / max(elapsed, 1e-9)
            print(
                f"epoch {epoch} done: val fθ={vloss['f_theta']:.4f} g_tot={vloss['g_total']:.4f} "
                f"(out={vloss['g_outcome']:.4f} fr={vloss['g_frozen']:.4f} an={vloss['g_anchor']:.4f}) "
                f"proxy={vloss['proxy']:.4f} dψ={vloss['d_psi']:.4f} tot={vloss['total']:.4f} "
                f"({elapsed:.1f}s, {rate:.0f} samples/s)",
                flush=True,
            )

            _save_modules_checkpoint(cfg, mods, optimizers, epoch, 0, vloss["total"], trunk_meta,
                                     Path(cfg.checkpoint_dir) / f"modules_epoch_{epoch}.pt")
            pos["best_val"] = min(pos["best_val"], vloss["total"])
            if vloss["total"] < best_val:
                best_val = vloss["total"]
                _best_path = Path(cfg.checkpoint_dir) / "best_modules.pt"
                _save_modules_checkpoint(cfg, mods, optimizers, epoch, 0, best_val, trunk_meta,
                                         _best_path)
                print(
                    T(
                        f"  [best] epoch {epoch}: val tot={best_val:.4f} → saved best_modules.pt",
                        f"  [最佳] epoch {epoch}：验证 tot={best_val:.4f} → 已保存 best_modules.pt",
                    ),
                    flush=True,
                )
                # Auto-export (user directive 2026-12-19): refresh the
                # play-ready inference file right after the best update.
                _auto_export_inference(cfg, mc, _best_path)
    except KeyboardInterrupt:
        path = Path(cfg.checkpoint_dir) / "modules_interrupt.pt"
        if pos["epoch"] >= 0:
            _save_modules_checkpoint(cfg, mods, optimizers, pos["epoch"], pos["batches_done"],
                                     pos["best_val"], trunk_meta, path)
            print(
                T(
                    f"\n[interrupt] Ctrl+C: saved {path} (epoch {pos['epoch']} @ batch {pos['batches_done']}, all 4 optimizer states)",
                    f"\n[中断] Ctrl+C：已保存 {path}（epoch {pos['epoch']} @ batch {pos['batches_done']}，含全部 4 份优化器状态）",
                ),
                flush=True,
            )
        else:
            print(
                T(
                    "\n[interrupt] Ctrl+C: no trained batch yet — no checkpoint saved",
                    "\n[中断] Ctrl+C：尚未训练任何 batch——未保存检查点",
                ),
                flush=True,
            )
        raise

    return val_losses
