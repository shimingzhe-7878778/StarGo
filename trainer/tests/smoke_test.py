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

"""冒烟测试：数据解析 → 前向 → 反传 → loss 下降。

用 Tiny 模型（ModelConfig.smoke）+ 少量真实数据（2 归档 × 4 npz），验证整条
监督核心训练链路在 CPU 上能跑通且 loss 随训练下降。

运行：
    PYTHON_GIL=0 python tests/smoke_test.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

# 确保能 import stargo 包
sys.path.insert(0, str(Path(__file__).parent.parent))

from stargo.config import TrainConfig
from stargo.data import build_datasets
from stargo.losses import total_loss
from stargo.models import STARGO, ModelConfig


def main() -> int:
    print("=== STARGO 监督核心冒烟测试 ===\n")

    # 1. 数据管线
    print("[1/5] 数据管线：build_datasets ...")
    cfg = TrainConfig.smoke()
    data_dir = Path(__file__).parent.parent.parent / "data"
    if not data_dir.exists():
        print(f"  ERROR: data dir not found: {data_dir}")
        return 1
    try:
        train_ds, val_ds = build_datasets(
            str(data_dir),
            max_files=cfg.max_files,
            max_npz=cfg.max_npz,
        )
        print(f"  OK: train={len(train_ds.archive_paths)} archives, "
              f"val={len(val_ds.archive_paths)} archives")
    except Exception as e:
        print(f"  ERROR: {e}")
        return 1

    # 2. 加载几个样本
    print("\n[2/5] 加载样本 ...")
    loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=False)
    try:
        batch = next(iter(loader))
        print(f"  OK: input={batch['input'].shape}, global={batch['global'].shape}, "
              f"policy={batch['policy_target'].shape}, "
              f"value={batch['value_target'].shape}, score={batch['score_target'].shape}")
    except Exception as e:
        print(f"  ERROR: {e}")
        return 1

    # 3. 模型前向
    print("\n[3/5] 模型前向 ...")
    model = STARGO(ModelConfig.smoke())
    print(f"  params: {sum(p.numel() for p in model.parameters()):,}")
    model.train()
    try:
        out = model(batch["input"], batch["global"])
        print(f"  OK: policy_logits={out['policy_logits'].shape}, "
              f"value={out['value'].shape}, score_logits={out['score_logits'].shape}")
    except Exception as e:
        print(f"  ERROR: {e}")
        return 1

    # 4. 损失计算
    print("\n[4/5] 损失计算 ...")
    try:
        loss, breakdown = total_loss(
            out["policy_logits"],
            out["value"],
            out["score_logits"],
            batch["policy_target"],
            batch["value_target"],
            batch["score_target"],
        )
        print(f"  OK: total={breakdown['total']:.4f}, "
              f"policy={breakdown['policy']:.4f}, "
              f"value={breakdown['value']:.4f}, score={breakdown['score']:.4f}")
    except Exception as e:
        print(f"  ERROR: {e}")
        return 1

    # 5. 训练几步，验证 loss 下降
    print("\n[5/5] 训练 3 步，验证 loss 下降 ...")
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    losses = []
    for step in range(3):
        optimizer.zero_grad()
        out = model(batch["input"], batch["global"])
        loss, breakdown = total_loss(
            out["policy_logits"],
            out["value"],
            out["score_logits"],
            batch["policy_target"],
            batch["value_target"],
            batch["score_target"],
        )
        loss.backward()
        optimizer.step()
        losses.append(breakdown["total"])
        print(f"  step {step + 1}: loss={breakdown['total']:.4f}")

    if losses[-1] < losses[0]:
        print(f"\n✓ 冒烟测试通过：loss {losses[0]:.4f} → {losses[-1]:.4f} (下降)")
        return 0
    else:
        print(f"\n✗ 冒烟测试失败：loss 未下降 {losses}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
