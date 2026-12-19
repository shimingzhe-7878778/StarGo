#!/usr/bin/env python3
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

"""STARGO supervised-core training entry point.

Usage:
    # Full training (GPU, all archives, 50 epochs)
    PYTHON_GIL=0 python train_stargo.py --data-dir ../data --epochs 50

    # Quick training (limit the number of archives)
    PYTHON_GIL=0 python train_stargo.py --data-dir ../data --max-files 4 --epochs 5

    # Smoke test (CPU, tiny model)
    PYTHON_GIL=0 python train_stargo.py --smoke

    # Resume from a checkpoint
    PYTHON_GIL=0 python train_stargo.py --resume checkpoints/best.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from stargo.config import TrainConfig
from stargo.i18n import T, set_lang
from stargo.models import ModelConfig
from stargo.trainer import train


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="STARGO supervised-core training")
    p.add_argument("--data-dir", type=str, default="data", help="data directory (contains *.tgz)")
    p.add_argument("--max-files", type=int, default=0, help="max number of archives (0 = all)")
    p.add_argument("--max-npz", type=int, default=None, help="max .npz per archive (None = all)")
    p.add_argument("--val-fraction", type=float, default=0.1, help="validation split fraction")
    p.add_argument(
        "--val-max-npz",
        type=int,
        default=None,
        help="max .npz per *validation* archive (None = follow --max-npz). Cap the val "
        "set separately on full-data runs to avoid ~30GB extra external-disk reads per epoch",
    )
    # ---- data loading policy (user directive 2026-12-19) ----
    p.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="mmap prefetch cache directory (put it on a fast local disk, e.g. ~/.cache/...): "
        "a background thread extracts soon-to-be-consumed archives into blob+index files and the "
        "training loop serves members through mmap instead of re-reading the slow external-disk "
        ".tgz through gzip. Consumed blobs are deleted (bounded window); None = pure streaming",
    )
    p.add_argument(
        "--prefetch-window",
        type=int,
        default=2,
        help="archives prefetched ahead per DataLoader worker (default 2)",
    )
    p.add_argument(
        "--cache-keep",
        action="store_true",
        help="keep prefetched blobs on disk for later epochs (default: release each blob "
        "after its archive is fully consumed — 用完释放)",
    )
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--no-cosine", action="store_true", help="disable cosine decay")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda", help="cuda or cpu")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    p.add_argument("--checkpoint-interval", type=int, default=5)
    p.add_argument(
        "--checkpoint-batches",
        type=int,
        default=500,
        help="save interrupt.pt every N trained batches within an epoch (0 = off). "
        "Combined with the exact-position Ctrl+C save: any interruption is resumable",
    )
    p.add_argument(
        "--max-grad-norm",
        type=float,
        default=1.0,
        help="global gradient-norm clip (0 = off). Insurance for multi-day runs: "
        "prevents one bad batch from poisoning AdamW's second moment; the gn= log "
        "field is the window mean of the pre-clip norm",
    )
    p.add_argument(
        "--ema-decay",
        type=float,
        default=0.9999,
        help="weight EMA decay rate (0 = off). Validation and best.pt carry the EMA "
        "weights (KataGo-style); averaging window ≈ 1/(1-decay) steps",
    )
    p.add_argument("--log-interval", type=int, default=100)
    p.add_argument("--resume", type=str, default=None, help="checkpoint path to resume from")
    p.add_argument(
        "--lang",
        choices=["en", "zh"],
        default=None,
        help="terminal output language: 'en' (default, English-first public repo) or "
        "'zh' (中文). Also settable via the STARGO_LANG environment variable; "
        "numeric progress lines stay language-neutral either way",
    )
    # ---- decoupled stage (paper §4.3) ----
    p.add_argument(
        "--stage",
        choices=["joint", "modules"],
        default="joint",
        help="'joint' = Pipeline-1 warmup (backbone+Titans+heads as one model); "
        "'modules' = decoupled stage: freeze the trunk from --modules-from and train "
        "f_θ / g_φ / style+proxy / d_ψ through four independent EI pipelines "
        "(gradient-level isolation)",
    )
    p.add_argument(
        "--modules-from",
        type=str,
        default=None,
        help="joint checkpoint providing the frozen backbone+Titans trunk (required with --stage modules)",
    )
    p.add_argument(
        "--gphi-snapshot",
        type=str,
        default=None,
        help="frozen g_φ snapshot (modules checkpoint) for the L_frozen stabilizer term (§3.4.2); "
        "disabled until a converged g_φ exists",
    )
    p.add_argument("--lambda-frozen", type=float, default=0.5, help="g_φ stabilizer weight (<1 by spec)")
    p.add_argument("--lambda-anchor", type=float, default=2.5, help="g_φ soft-anchor weight (paper range 2.0-3.0)")
    p.add_argument("--smoke", action="store_true", help="smoke test (tiny model, CPU)")
    p.add_argument(
        "--tiny",
        action="store_true",
        help="run the real training config with the tiny model (ModelConfig.smoke; CPU-feasible)",
    )
    p.add_argument(
        "--mini",
        action="store_true",
        help="paper-scale ~25M backbone (ModelConfig.mini: cnn_base=88 + swin_dim=256), "
        "the minimal real-training prototype",
    )
    p.add_argument(
        "--lr-schedule",
        choices=["polynomial", "cosine"],
        default="polynomial",
        help="polynomial = paper §4.1 eta_0/(1+t) (default); cosine = legacy training-log baseline (warmup+cosine)",
    )
    p.add_argument(
        "--auto-batch",
        action="store_true",
        help="auto-calibrate batch_size on GPU to fill the VRAM target (doubling probe + 0.85 safety factor), overriding --batch-size",
    )
    p.add_argument(
        "--vram-target-gb",
        type=float,
        default=20.0,
        help="auto-batch VRAM target in GiB (default 20; actual = min(target, free VRAM × 0.92))",
    )
    p.add_argument(
        "--max-batch",
        type=int,
        default=0,
        help="auto-batch cap (0 = unlimited). Larger batches save VRAM but take fewer "
        "optimizer steps per epoch; e.g. 512 trades ~3.4x more steps",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.lang:  # explicit flag overrides the STARGO_LANG env default
        set_lang(args.lang)

    if args.smoke or args.tiny:
        model_cfg = ModelConfig.smoke()
    elif args.mini:
        model_cfg = ModelConfig.mini()
    else:
        model_cfg = None

    if args.smoke:
        cfg = TrainConfig.smoke()
        cfg.data_dir = args.data_dir
        print(
            T("[smoke] using tiny model + CPU smoke config",
              "[冒烟] 使用微型模型 + CPU 冒烟配置")
        )
    else:
        cfg = TrainConfig(
            data_dir=args.data_dir,
            max_files=args.max_files,
            max_npz=args.max_npz,
            val_fraction=args.val_fraction,
            val_max_npz=args.val_max_npz,
            cache_dir=args.cache_dir,
            prefetch_window=args.prefetch_window,
            cache_keep=args.cache_keep,
            batch_size=args.batch_size,
            epochs=args.epochs,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            warmup_epochs=args.warmup_epochs,
            cosine_lr_decay=not args.no_cosine,
            lr_schedule=args.lr_schedule,
            seed=args.seed,
            max_grad_norm=args.max_grad_norm,
            ema_decay=args.ema_decay,
            device=args.device,
            num_workers=args.num_workers,
            auto_batch=args.auto_batch,
            vram_target_gb=args.vram_target_gb,
            max_batch=args.max_batch,
            checkpoint_dir=args.checkpoint_dir,
            checkpoint_interval=args.checkpoint_interval,
            checkpoint_batches=args.checkpoint_batches,
            log_interval=args.log_interval,
            stage=args.stage,
            modules_from=args.modules_from,
            gphi_snapshot=args.gphi_snapshot,
            lambda_frozen=args.lambda_frozen,
            lambda_anchor=args.lambda_anchor,
        )

    print(T(f"config: {cfg}", f"配置：{cfg}"))
    try:
        val_losses = train(cfg, resume_from=args.resume, model_cfg=model_cfg)
        print(
            T(
                f"\nfinal validation losses: {val_losses}",
                f"\n最终验证损失：{val_losses}",
            )
        )
        return 0
    except KeyboardInterrupt:
        # train() already persisted interrupt.pt when a completed epoch existed.
        print(
            T("\ntraining interrupted (Ctrl+C)", "\n训练已中断（Ctrl+C）"),
            file=sys.stderr,
        )
        return 130
    except Exception as e:
        print(T(f"training failed: {e}", f"训练失败：{e}"), file=sys.stderr)
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())