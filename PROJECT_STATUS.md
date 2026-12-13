# STARGO 项目完成状态

> **English summary (historical snapshot, originally in Chinese)**: Phase-1 completion status of the project as of 2026-11-29. Kept as a historical record; several modules mentioned here (notably SG-MAS) were removed from the paper and codebase in later revisions (2026-12-05/06). See [`PAPER.md`](PAPER.md) for the authoritative specification and the root [`README.md`](README.md) for current usage.

**日期**: 2026-11-29  
**版本**: Phase 1 完成  
**许可**: MIT

> **注记（2026-12-06）**: 本文件为 Phase 1 历史快照。其中提到的 SG-MAS（原论文 §3.13）
> 已在论文 2026-12-05 修订中移除，engine 代码亦按用户决策于 2026-12-06 彻底移除
> （`engine/src/memory/` 删除，模块数 16→15）。下文保留原始记录不改写。

## 项目概览

STARGO 是一个模块化围棋 AI 系统，包含：
- **Rust 运行时**（`engine/`）：训练程序原型，全模块就位
- **Python 训练侧**（`trainer/`）：监督核心训练程序，150.5M 参数模型

## 已完成内容

### 1. Rust 运行时原型（Phase 1）✅

**提交**: `2c21488 feat(engine): STARGO Rust 训练程序原型 Phase 1`

**实现**（41 个源文件，~4300 行）：
- **数据管线**：`.tgz→.npz→.npy` 真实解析（7 字段）
- **围棋核心**：规则引擎（合法着/提子/自杀/一点劫/位置超劫）+ 比目·计点计分 + D4 Zobrist
- **神经模块**：f_θ/g_φ/d_ψ/路由 手写反传 + SGD（经 f64 有限差分单测校验）
- **搜索/调度/记忆**：MCTS 空壳、LFCS、SG-MAS
- **训练编排**：Algorithm 11 两条数据流（真实 npz 训练 + 合成棋局推理）

**验证**：
- 20 项单元测试全绿
- 端到端运行：loss 随轮次下降（f_θ 4.33→4.14、d_ψ 0.175→0.156）
- 终局比目计分正确（`area 32:39.5 (W)`）

### 2. Python 训练侧（监督核心）✅

**提交**: `9b8c123 feat(trainer): 完成 STARGO Python 训练侧（监督核心）`

**实现**（11 个 Python 文件，~2500 行）：
- **数据管线**：KataGo 兼容解包（22×46B → 22×19×19）+ 目标归一化
- **模型架构**（150.5M 参数）：
  - HybridBackbone（148M）：ResNet18 CNN + 4层8头 Swin Transformer，门控融合
  - Titans 记忆（788K）：3层 MLP 残差校正
  - 三头：f_θ 策略（458K）、g_φ 价值（273K）、Score（704K）
- **损失函数**：KL 散度 + MSE + 交叉熵
- **训练循环**：AdamW + cosine 衰减 + warmup + 验证 + 检查点

**验证**：
- 冒烟测试：tiny 模型（308K）+ CPU + 真实数据，loss 12.65→10.94
- 完整模型验证：150.5M 参数，前向输出形状正确

### 3. 开发环境配置 ✅

- **Python 3.15.2 无 GIL** + torch 2.15.0+cu132（`stargo_env315t`）
- **Rust 工具链**：rustc/cargo 1.99.1
- **LSP 配置**：rust-analyzer（`.lsp.json`）+ folder trust
- **Git 配置**：用户身份 时铭喆 <github7878778@outlook.com>

## Git 历史

```
a8efe89 chore: 添加 __pycache__ 到 .gitignore 并清理已提交文件
9b8c123 feat(trainer): 完成 STARGO Python 训练侧（监督核心）
2c21488 feat(engine): STARGO Rust 训练程序原型 Phase 1
0a9946d Initial commit
```

**文件统计**：
- Rust: 41 个源文件，~4300 行
- Python: 11 个文件，~2500 行
- 文档: README.md, COMPLETION.md, QWEN.md

## 运行命令

### Rust 运行时

```bash
cd engine
cargo test --lib                    # 20 项测试
cargo run -- --archive ../data/2026-01-01npzs.tgz --max-npz 4 --epochs 5
```

### Python 训练侧

```bash
cd trainer
# 冒烟测试（CPU，tiny 模型）
PYTHON_GIL=0 python tests/smoke_test.py

# 完整模型验证
PYTHON_GIL=0 python tests/verify_full_model.py

# 快速训练（限制归档数）
PYTHON_GIL=0 python train_stargo.py --data-dir ../data --max-files 4 --epochs 5

# 完整训练（GPU，所有归档）
PYTHON_GIL=0 python train_stargo.py --data-dir ../data --epochs 50 --batch-size 64
```

## 关键约束

1. **PYTHON_GIL=0 必须**：triton 3.9.0 C 绑定未声明 free-threading 安全，默认导入会重新启用 GIL
2. **llama.cpp 不可杀**：GPU 显存被推理后端占用 23/24GB（是编码 Agent 自身后端）
3. **MIT 许可**：所有代码遵循 MIT，每文件带版权头

## 下一阶段（Phase 2）

1. **权重桥**：PyTorch → safetensors → Rust 加载器（最高优先）
2. **Titans 在线更新**：惊喜度驱动的动量更新（Algorithm 1）
3. **LoRA 分支进化**：5 个风格分支的神经达尔文主义迭代（Algorithm 6）
4. **MCTS 集成**：f_θ 指导的搜索树

详见 `engine/README.md` 的 Phase 2 计划。

## 文档

- `README.md`：项目总览
- `QWEN.md`：工作目录说明（架构、环境、数据格式）
- `engine/README.md`：Rust 运行时文档
- `trainer/README.md`：Python 训练侧文档
- `trainer/COMPLETION.md`：Python 训练侧完成总结
- `PAPER.md`：项目概念论文（架构规格，1054 行）

## 总结

STARGO Phase 1 已完成：
- ✅ Rust 运行时原型（全模块就位 + 真实学习动力学 + 完整规则引擎）
- ✅ Python 训练侧（监督核心，150.5M 参数模型，冒烟测试通过）
- ✅ 开发环境配置（Python 3.15t + Rust + LSP）
- ✅ Git 快照（3 个提交，工作区干净）

项目已具备进入 Phase 2 的基础。
