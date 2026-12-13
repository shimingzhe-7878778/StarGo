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

# STARGO Python 训练侧（监督核心）

论文 §3.2 / §4.2-4.5 定义的 **监督核心** 训练程序，用 `data/` 里的 KataGo 风格
自博弈 `.npz` 归档训练：

> **English summary**: PyTorch training side for the STARGO supervised core (paper §3.2, §4.2–4.5), trained on KataGo-format self-play archives. Two stages (paper §4.3): `--stage joint` (Pipeline-1 warmup: CNN+Swin backbone + Titans + policy/value/score heads as one model) and `--stage modules` (decoupled: frozen trunk + four independent EI pipelines — f_θ search policy, g_φ hybrid-supervised evaluator, StyleEncoder+OpponentProxy look-ahead pre-training, d_ψ decision net — with gradient-level isolation). Includes `train_stargo.py` (CLI), `train_gpu.sh` (full-data GPU launcher with auto batch calibration, EMA, gradient clipping, mid-epoch interrupt-safe checkpoints) and the safetensors exporters (`export_weights.py`, `export_backbone.py`, `export_inference.py` — decoupled-v2 schema) that bridge weights to the Rust engine. The body below is in Chinese; see the root [`README.md`](../README.md) for the English quick start.

- **主干**：ResNet18 风格 CNN 分支 + 4 层 8 头 Swin Transformer 分支，门控融合
  `α·f_cnn + (1-α)·f_swin`，输出 512 维特征（论文默认 α=0.3）。
- **Titans 记忆**：3 层 MLP（隐藏 512，~800K 参数），残差校正。
- **三头**：f_θ 策略头（362 着 KL 散度）、g_φ 价值头（MSE）、score 头（842 类
  交叉熵）。
- **训练配置**（论文 §4.5 + 训练日志基线）：AdamW，lr 1e-3，weight_decay 1e-4，
  cosine 衰减 + 5 epoch warmup，batch 64，seed 42。

## 目录结构

```
trainer/
├── stargo/
│   ├── config.py         # TrainConfig（默认 + smoke 配置）
│   ├── data/
│   │   ├── tgz.py        # .tgz 流式读取 .npz
│   │   ├── katago.py     # KataGo 解包（22×46B → 22×19×19 平面）+ 目标归一化
│   │   └── dataset.py    # IterableDataset + 按日归档 train/val 切分
│   ├── models/
│   │   ├── swin.py       # Swin Transformer（窗口注意力 + 相对位置偏置 + 移位）
│   │   └── model.py      # STARGO 整体模型 + ResNet18 分支 + Titans + 三头
│   ├── losses.py         # KL / MSE / 交叉熵 + 加权总损失
│   └── trainer.py        # 训练循环（cosine+warmup、验证、检查点）
├── train_stargo.py       # CLI 入口
├── export_weights.py     # 权重桥导出（三头 + 黄金向量 → safetensors）
└── tests/
    └── smoke_test.py     # 冒烟测试（数据解析 → 前向 → 反传 → loss 下降）
```

## 运行

**冒烟测试**（CPU，小 batch，验证整条链路）：

```bash
cd trainer
PYTHON_GIL=0 python tests/smoke_test.py
```

**完整训练**（需 GPU；默认 `data/` 下所有归档，50 epoch）：

```bash
cd trainer
PYTHON_GIL=0 python train_stargo.py --data-dir ../data --epochs 50 --batch-size 64
```

**快速训练**（限制归档数，冒烟用）：

```bash
PYTHON_GIL=0 python train_stargo.py --data-dir ../data --max-files 4 --epochs 5 --batch-size 16
```

**断点续训**：

```bash
PYTHON_GIL=0 python train_stargo.py --resume checkpoints/best.pt
```

## 关键约束

1. **必须 `PYTHON_GIL=0` 启动**：torch 2.15.0 的 triton 3.9.0 C 绑定未声明
   free-threading 安全，默认导入会重新启用整个解释器 GIL，无 GIL 特性失效。
2. **解释器**：用 `/home/shimingzhe/stargo_env315t/bin/python`（Python 3.15.2
   free-threading + torch 2.15.0+cu132）。
3. **数据**：`data/` 下 208 个 `YYYY-MM-DDnpzs.tgz`，每个 ~880MB，~37000 个
   `.npz`。全量遍历很慢，冒烟测试用 `--max-files 2 --max-npz 4`。
4. **检查点**：输出到 `checkpoints/`（已 gitignore）。

## 与 Rust 运行时的关系（权重桥 v0 ✅）

本 Python 训练侧产出权重；Rust 运行时（`engine/`）加载这些权重做推理/搜索/
调度。**权重桥 v0 已打通**：`export_weights.py` 把三个监督头
（`policy_head`/`value_head`/`score_head`）+ 确定性黄金测试向量导出为
safetensors（手写编码器，零新依赖），Rust 侧 `engine/src/weights.rs` 解析并
重建为 `Mlp`，前向输出与 PyTorch 对齐（实测 max|Δ| ≈ 5e-7，容差 1e-4）。

```bash
# 导出（完整 150.5M 配置的三头，~5.75MB；--smoke 用 tiny 配置）
cd trainer && PYTHON_GIL=0 python export_weights.py
# Rust 侧验证（exit 0 = 通过）
cd engine && cargo run -- --verify-weights --weights ../checkpoints/stargo_heads.safetensors
```

CNN+Swin 主干的导出/加载待 Rust 侧主干落地后实现（见 `engine/README.md`
Phase 2 任务 1 的边界说明）。

## MIT 许可

所有代码遵循 MIT 许可（见仓库根 `LICENSE`）。每个 Python 文件顶部带
`Copyright (c) 2026 STARGO Contributors` 头。
