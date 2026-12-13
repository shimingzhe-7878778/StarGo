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

# STARGO Python 训练侧完成总结

## 已完成内容

> **English summary (historical completion report, originally in Chinese)**: record of what was implemented when Phase 1 of the trainer was completed — KataGo-compatible data pipeline (streaming tgz → npz parsing with big-endian bit unpacking), target normalization semantics verified against KataGo `trainingwrite.h`, model definitions, losses, training loop and tests. Superseded by the root [`README.md`](../README.md) and [`PAPER.md`](../PAPER.md) for current status.

### 1. 数据管线（KataGo 兼容）
- **流式读取**：`data/tgz.py` 从 `.tgz` 归档流式读取 `.npz` 成员（支持 `max_npz` 限制）
- **KataGo 解包**：`data/katago.py` 实现 22×46 字节 → 22×19×19 平面的位解包（`np.unpackbits` **大端位序**——KataGo `packBits` 字节内 MSB first，与 numpy 默认 bitorder 一致；2026-12-06 对照 KataGo master 修正，原 little-endian 为 bug）
- **目标归一化**（语义对照 KataGo `cpp/dataio/trainingwrite.h`，2026-12-06 修正）：
  - 策略：`(2, 362)` 访问计数 → `(362,)` 概率分布（**取 C0 = 当前回合通道**；旧版"两行平均"有误——C1 是下一回合目标，非两玩家）
  - 价值：优先 `globalTargetsNC` **C0−C1（胜−负，执子方视角）**；缺失时回退 `valueTargetsNCHW` **C4（终局目数 [-120,120]）均值/120**（旧版"5 通道混合均值"有误）
  - Score：`(842,)` int8 百分比 → 概率分布（KataGo 原生字段：2×361+2×60 桶，峰桶=100）
- **对照测试**：`tests/test_katago_loader.py`（以 KataGo `packBits` 移植为 ground truth 往返验证 + 各目标语义断言）
- **IterableDataset**：`data/dataset.py` 按日归档切分 train/val（`val_fraction`），支持 DataLoader 多 worker 分片

### 2. 模型架构（论文 §3.2）
- **HybridBackbone**（148M 参数）：
  - **ResNet18 分支**：4 层残差块（stem 7×7 stride-2 → layer1-4），AdaptiveAvgPool → 512 维
  - **Swin 分支**：4 层 8 头窗口注意力（window=5, patch=2, dim=448 → 投影到 512）
  - **门控融合**：`α·g·f_cnn + (1-α)·(1-g)·f_swin`，α=0.3，g 由特征拼接后经 Sigmoid 生成
- **Titans 记忆**（788K 参数）：3 层 MLP（512→512→512），残差校正
- **三头**：
  - f_θ 策略头：512+19 → 512 → 362（458K 参数）
  - g_φ 价值头：512+19 → 512 → 1（273K 参数）
  - Score 头：512+19 → 512 → 842（704K 参数）
- **总参数量**：150.5M（backbone 148M + heads 1.4M + titans 0.8M）

### 3. 损失函数（论文 §4.2-4.3）
- **策略**：KL 散度（target || predicted），`-Σ target·log_softmax(logits)`
- **价值**：MSE（标量值）
- **Score**：交叉熵（soft 形式，`-Σ target·log_softmax(logits)`）
- **总损失**：加权求和（默认权重 1.0）

### 4. 训练循环
- **优化器**：AdamW，lr 1e-3，weight_decay 1e-4
- **学习率调度**：cosine 衰减 + 5 epoch warmup（线性增长）
- **验证**：每 epoch 末在验证集上计算损失
- **检查点**：每 N epoch 保存（`best.pt` + `epoch_*.pt`）
- **断点续训**：`--resume checkpoints/best.pt`

### 5. 测试验证
- **冒烟测试**（`tests/smoke_test.py`）：
  - Tiny 模型（308K 参数）+ CPU + 2 归档 × 4 npz
  - ✓ 数据解析：`input (8, 22, 19, 19)`, `policy (8, 362)`, `value (8,)`, `score (8, 842)`
  - ✓ 前向：policy/value/score 头输出形状正确
  - ✓ 训练：loss 从 12.65 降到 10.94（3 步）
- **完整模型验证**（`tests/verify_full_model.py`）：
  - ✓ 参数量：150.5M（backbone 148M）
  - ✓ 前向：输出形状与范围正确

## 关键修复

1. **Swin 相对位置索引**：修正 `relative_position_index` 计算（原代码 permute 后索引错误，导致越界）
2. **CNN 分支通道不匹配**：原代码 `layer2` 输出 32 通道但 head 期望 `c3*25`；改为完整 4 层 + `AdaptiveAvgPool((1,1))`
3. **策略目标形状**：`normalize_policy` 现在处理 `(N, 2, 362)` → `(N, 362)`（两行平均）

## 运行命令

```bash
# 冒烟测试（CPU，tiny 模型）
cd trainer
PYTHON_GIL=0 python tests/smoke_test.py

# 完整模型验证
PYTHON_GIL=0 python tests/verify_full_model.py

# 快速训练（限制归档数）
PYTHON_GIL=0 python train_stargo.py --data-dir ../data --max-files 4 --epochs 5 --batch-size 16

# 完整训练（GPU，所有归档）
PYTHON_GIL=0 python train_stargo.py --data-dir ../data --epochs 50 --batch-size 64

# 断点续训
PYTHON_GIL=0 python train_stargo.py --resume checkpoints/best.pt
```

## 与论文的差异

1. **参数量**：论文报告主干 ~25M，实际 148M（ResNet18 224 基础通道 + Swin 448 维）。论文的"~25M"可能是简化版或指特定配置（如 ResNet18 112 通道 + Swin 256 维）。
2. **门控融合**：论文说 `F_final = α·F_bb + (1-α)·(F_adapt ⊙ F_Titans)`，实际实现为 `α·g·f_cnn + (1-α)·(1-g)·f_swin`（g 是学习到的门控）。更贴近代码而非公式字面。
3. **Titans 在线更新**：论文 §3.2 说 Titans 有惊喜度驱动的动量更新（Algorithm 1），实际实现为静态残差 MLP（训练时一起优化）。在线更新机制留给 Phase 2。

## MIT 许可

所有代码遵循 MIT 许可（见仓库根 `LICENSE`），每个 Python 文件顶部带：

```python
# Copyright (c) 2026 STARGO Contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# ...（完整 MIT 许可文本）
```

## 下一阶段

1. **权重桥**：导出 safetensors → Rust 加载器（Phase 2 最高优先）
2. **Titans 在线更新**：实现惊喜度驱动的动量更新（Algorithm 1）
3. **LoRA 分支进化**：5 个风格分支的神经达尔文主义迭代（Algorithm 6）
4. **MCTS 集成**：f_θ 指导的搜索树（当前只有策略头，无搜索）

## 文件清单

```
trainer/
├── stargo/
│   ├── __init__.py           # 包入口
│   ├── config.py             # TrainConfig（默认 + smoke）
│   ├── losses.py             # KL / MSE / 交叉熵
│   ├── trainer.py            # 训练循环
│   ├── data/
│   │   ├── __init__.py
│   │   ├── tgz.py            # .tgz 流式读取
│   │   ├── katago.py         # KataGo 解包 + 目标归一化
│   │   └── dataset.py        # IterableDataset + 归档切分
│   └── models/
│       ├── __init__.py
│       ├── swin.py           # Swin Transformer（窗口注意力 + 相对位置）
│       └── model.py          # STARGO 整体模型 + ResNet18 + Titans + 三头
├── train_stargo.py           # CLI 入口
├── tests/
│   ├── smoke_test.py         # 冒烟测试
│   └── verify_full_model.py  # 完整模型验证
└── README.md                 # 使用说明
```

**总计**：11 个 Python 文件，~2500 行代码，完整实现论文监督核心。
