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

"""STARGO 监督核心训练入口。

用法:
    # 完整训练（GPU，所有归档，50 epoch）
    PYTHON_GIL=0 python train_stargo.py --data-dir ../data --epochs 50

    # 快速训练（限制归档数）
    PYTHON_GIL=0 python train_stargo.py --data-dir ../data --max-files 4 --epochs 5

    # 冒烟测试（CPU，tiny 模型）
    PYTHON_GIL=0 python train_stargo.py --smoke

    # 断点续训
    PYTHON_GIL=0 python train_stargo.py --resume checkpoints/best.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from stargo.config import TrainConfig
from stargo.models import ModelConfig
from stargo.trainer import train


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="STARGO 监督核心训练")
    p.add_argument("--data-dir", type=str, default="data", help="数据目录（含 *.tgz）")
    p.add_argument("--max-files", type=int, default=0, help="最大归档数（0=全部）")
    p.add_argument("--max-npz", type=int, default=None, help="每归档最大 .npz 数（None=全部）")
    p.add_argument("--val-fraction", type=float, default=0.1, help="验证集比例")
    p.add_argument(
        "--val-max-npz",
        type=int,
        default=None,
        help="验证集每归档最大 .npz 数（None=跟随 --max-npz）。全量训练时给验证集单独设上限，"
        "避免每 epoch 多读 ~30GB 外接盘",
    )
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--no-cosine", action="store_true", help="禁用 cosine 衰减")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda", help="cuda 或 cpu")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    p.add_argument("--checkpoint-interval", type=int, default=5)
    p.add_argument(
        "--checkpoint-batches",
        type=int,
        default=500,
        help="epoch 内每 N 个已训练批次存一次 interrupt.pt（0=关闭）。"
        "配合 Ctrl+C 精确位置保存：任何时点中断都可续训",
    )
    p.add_argument(
        "--max-grad-norm",
        type=float,
        default=1.0,
        help="全局梯度范数裁剪（0=关闭）。多天训练的保险丝：防单个坏批次"
        "污染 AdamW 二阶矩；日志行 gn= 为窗口平均裁剪前范数",
    )
    p.add_argument(
        "--ema-decay",
        type=float,
        default=0.9999,
        help="权重 EMA 衰减率（0=关闭）。验证与 best.pt 使用 EMA 权重"
        "（KataGo 同款）；窗口 ≈ 1/(1-decay) 步",
    )
    p.add_argument("--log-interval", type=int, default=100)
    p.add_argument("--resume", type=str, default=None, help="断点续训的检查点路径")
    p.add_argument("--smoke", action="store_true", help="冒烟测试（tiny 模型，CPU）")
    p.add_argument(
        "--tiny",
        action="store_true",
        help="用 tiny 模型（ModelConfig.smoke）跑真实训练配置（CPU 可承受）",
    )
    p.add_argument(
        "--mini",
        action="store_true",
        help="论文尺度 ~25M 主干（ModelConfig.mini：cnn_base=88 + swin_dim=256）的真实训练最简原型",
    )
    p.add_argument(
        "--lr-schedule",
        choices=["polynomial", "cosine"],
        default="polynomial",
        help="polynomial = 论文 §4.1 的 eta_0/(1+t)（默认）；cosine = 旧训练日志基线（warmup+cosine）",
    )
    p.add_argument(
        "--auto-batch",
        action="store_true",
        help="GPU 下自动校准 batch_size 吃满显存目标（倍增探测 + 0.85 安全系数），覆盖 --batch-size",
    )
    p.add_argument(
        "--vram-target-gb",
        type=float,
        default=20.0,
        help="auto-batch 的显存目标 GiB（默认 20，实际取 min(目标, 空闲显存×0.92)）",
    )
    p.add_argument(
        "--max-batch",
        type=int,
        default=0,
        help="auto-batch 上限（0=不限）。大 batch 省显存但每 epoch 优化步数少、收敛慢；"
        "如 512 可换 ~3.4 倍步数",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()

    if args.smoke or args.tiny:
        model_cfg = ModelConfig.smoke()
    elif args.mini:
        model_cfg = ModelConfig.mini()
    else:
        model_cfg = None

    if args.smoke:
        cfg = TrainConfig.smoke()
        cfg.data_dir = args.data_dir
        print("[smoke] 使用 tiny 模型 + CPU 冒烟配置")
    else:
        cfg = TrainConfig(
            data_dir=args.data_dir,
            max_files=args.max_files,
            max_npz=args.max_npz,
            val_fraction=args.val_fraction,
            val_max_npz=args.val_max_npz,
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
        )

    print(f"配置: {cfg}")
    try:
        val_losses = train(cfg, resume_from=args.resume, model_cfg=model_cfg)
        print(f"\n最终验证损失: {val_losses}")
        return 0
    except KeyboardInterrupt:
        # train() already persisted interrupt.pt when a completed epoch existed.
        print("\n训练已中断（Ctrl+C）", file=sys.stderr)
        return 130
    except Exception as e:
        print(f"训练失败: {e}", file=sys.stderr)
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
