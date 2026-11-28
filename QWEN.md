# QWEN.md — STARGO 项目工作目录说明

## 项目概述

本目录是 **STARGO**（模块化围棋 AI 系统）的**数据与训练工作目录**，不是代码仓库。

- 项目规格定义在同目录的 `论文.txt`（英文概念论文，约 1050 行）：*A Modular AI Game-Playing Architecture Based on Static Frozen Backbone and Multi-Process Isolation for Computer Go*。
- 架构核心：静态冻结的 CNN + Swin Transformer 混合主干（约 25M 参数，训练日志显示 25,106,944）+ 可独立训练（Expert Iteration，监督式）的 MCTS 神经模块：搜索策略网络 f_θ、前瞻评估网络 g_φ（混合监督：冻结评估器 + 规则引擎锚点）、决策网络 d_ψ；另有 5 个 LoRA 风格分支、Titans 长期记忆、SG-MAS 局内情景记忆、规则专家合规门、元控制器与 LFCS 无锁并发调度。
- 论文声明完整端到端实现将在录用后开源（MIT，见 `LICENSE`）。**当前仓库内尚无任何源代码**（git 仅一个空 Initial commit，全部文件未跟踪）。训练日志（`logs/train_*.log`）表明训练脚本曾在别处运行，编写/查找代码时注意代码可能位于本目录之外。

## 目录结构

```
stargo/
├── 论文.txt              # 项目概念论文（架构规格，最重要参考）
├── requirements.txt      # torch==2.15.0, torchvision==0.29.2, torchaudio==2.11.1, numpy, sgfmill==1.1.1
├── .python-version       # 指向 venv: /home/shimingzhe/stargo_env315t/bin/python
├── LICENSE               # MIT, STARGO Contributors
├── engine/               # Rust 训练程序原型（Cargo 工程，产物 `stargo`，见 engine/README.md）
├── data/                 # 每日自博弈数据归档（tgz），约 157GB，勿提交 git
├── checkpoints/          # 训练检查点输出目录（当前为空，*.pt 被 gitignore）
├── train/
│   └── frozen_backbone/  # 冻结主干检查点存放位置（当前为空）
└── logs/                 # train_*.log 文本日志 + tb_*/ TensorBoard events
```

## 技术栈与环境

**技术栈决策（2026-11-14 初始，2026-11-21 更新，用户指定）**：
- 训练用 Python + PyTorch，**尽量用最新 Python 解释器**（当前为 3.15t 无 GIL 构建，前提 PyTorch 已适配——torch 2.15.0 起官方提供 cp315t wheel）。
- **所有运行时组件一律用 Rust**：推理、运行时权重更新（如 Titans 动态校正）、调度（LFCS 等）全部在 Rust 侧实现，推理/运行时路径不引入 Python。
- **兼容优先级：先本地（Linux x86_64 + NVIDIA CUDA）→ 再 Windows → 再其他硬件/软件平台**。选依赖时优先保证本地可用，其次确认 Windows wheel 存在，最后才考虑 ARM/macOS 等平台；不为次要平台牺牲本地性能。

**训练环境 venv**：`/home/shimingzhe/stargo_env315t/bin/python`（2026-11-21 建立并验证）
- Python **3.15.2 free-threading build（无 GIL）**，uv 托管（`uv python install 3.15t`）
- torch **2.15.0+cu132**（PyPI 默认 wheel 捆绑 CUDA 13.2 栈：cudnn 9.26 / nccl 2.30 / cublas 13.4 + triton 3.9.0）、torchvision 0.29.2、torchaudio 2.11.1、numpy 2.5.5、sgfmill 1.1.1
- GPU：NVIDIA GeForce RTX 5090 D v2（24GB，compute capability 12.0），CUDA 13.2 与驱动 615.71 兼容，已验证 matmul/Conv/Transformer 前向反向
- ⚠️ **运行训练脚本必须加 `PYTHON_GIL=0`（或 `-Xgil=0`）**：triton 3.9.0 的 C 绑定未声明 free-threading 安全，默认导入时会把整个解释器的 GIL 重新启用，无 GIL 特性失效；且运行中途切换 GIL 状态会引发 cuDNN 报错。triton 目前只有 3.9.0，无更新的补丁可升级，此环境变量是必须的。
- 旧 venv `/home/shimingzhe/stargo_env`（Python 3.12.14 + torch 2.13.0+cu130）暂保留作回退，确认新环境稳定后可删除。
- **跨平台 wheel 覆盖（torch 2.15.0）**：cp315 与 cp315t 均有 manylinux x86_64 / aarch64、win_amd64、macosx arm64 wheel——同一套"3.15t + torch 2.15.0"组合可平移到 Windows 与 ARM 平台（Windows 侧无 GIL 构建同样可用）。

- Rust 侧工程已建立为 **`engine/` Cargo 工程**（2026-11-22 起）：见下方"Rust 训练原型（engine/）"。按兼容优先级，目标平台顺序为 Linux x86_64 → Windows → 其他。
- 关键衔接点：PyTorch 训练产出的权重（冻结主干 25M 参数及各可训练模块）需导出为 Rust 可加载的格式（如 safetensors 或自定义二进制），具体约定待定（TODO）。

## Rust 训练原型（engine/）

`engine/` 是论文架构的 **Rust 训练程序原型**（`cargo build` 产物即 .gitignore 预留的 `stargo`）。原则：全部模块就位、模块间/数据间交互真实接通，神经计算用"简化逻辑"（小线性/MLP 桩，不建 CNN+Swin/autodiff/GPU），但**核心网络做真实手写反传+SGD**。

- **真实**：数据管线（`.tgz→.npz→.npy` 解析 7 字段）；围棋规则引擎（合法着/落子/提子/自杀/一点劫/**位置超劫**/**比目·计点计分**/提子计数）；D4 规范化 Zobrist 哈希；f_θ/g_φ/d_ψ/路由 手写反传 + 真实 loss（KL/MSE/交叉熵）随轮次下降；手写反传经 f64 有限差分单测严格校验。
- **简化/占位**：Titans/LoRA/规则专家/元控制器/认知校准的 `step` 只计数（论文中本就离线冻结或延后）；MCTS 空壳（f_θ 选择 + g_φ 规则引擎前瞻，每轮从训练侧刷新副本）；LFCS 单线程结构演示；DFPN 覆盖桩；硬件 cgroups/PSI 模拟。
- **两条数据流**（Algorithm 11）：训练路径消费真实 npz 特征与标签；推理路径用规则引擎生成的合成棋局驱动 MCTS→规则专家门→融合→d_ψ→SG-MAS→LFCS，轮末规则引擎对终局比目计分入报告。
- 运行：`cd engine && cargo run -- --archive ../data/2026-01-01npzs.tgz --max-npz 4`（默认 5 轮、lr 0.1）；测试：`cargo test --lib`（20 项全绿）。详见 `engine/README.md`。

## 数据格式（data/）

**归档命名**：`YYYY-MM-DDnpzs.tgz`，共 208 个（2026-01-01 → 2026-07-27，每日约 879MB，"npzs" 即 KataGo 系 npz 流式数据格式）。

**内部结构**（以 2026-01-01 为例）：

```
2026-01-01npzs/
├── kata1-b28c512nbt-s12133626112-d5640204584/   # 会话目录：节点名-哈希-s(搜索量)-d(深度)
└── kata1-b28c512nbt-s12163512064-d5648012427/   # 每天约 2 个会话目录，合计约 37000 个 .npz
```

**每个 .npz 含 N 条样本**（观察值 N=38），字段（KataGo npzs 兼容 + 自定义扩展）：

| 键 | 形状 | dtype | 说明 |
|---|---|---|---|
| `binaryInputNCHWPacked` | (N, 22, 46) | uint8 | KataGo 风格 19×19 打包二进制平面输入（22 平面 × 46 字节） |
| `globalInputNC` | (N, 19) | float32 | KataGo 全局特征（19 维） |
| `policyTargetsNCMove` | (N, 2, 362) | int16 | 策略目标，362 = 361 点 + 提；值域 0~约 1e4（访问计数），两行语义需对照生成端确认 |
| `globalTargetsNC` | (N, 64) | float32 | 全局目标（含胜率、分数及大量大数值字段，语义需对照生成端确认） |
| `scoreDistrN` | (N, 842) | int8 | 分数分类分布，每条样本 sum=100（百分比），842 个类别 |
| `valueTargetsNCHW` | (N, 5, 19, 19) | int8 | 自定义空间价值目标（5 通道），观察值域 -120~120 |
| `qValueTargetsNCMove` | (N, 3, 362) | int16 | 自定义 Q 值目标（3 通道 × 362 着法），观察值域约 ±32000 |

> 注意：`valueTargetsNCHW`、`qValueTargetsNCMove`、842 维 `scoreDistrN` 并非标准 KataGo 字段，属本项目自定义扩展；精确语义以数据生成端代码为准（不在本目录）。

**常用数据操作命令**：

```bash
# 列出某日归档内容
tar -tzf data/2026-01-01npzs.tgz | head

# 只解压单个 npz（避免全量解压 879MB）
mkdir -p /tmp/npz_probe && tar -xzf data/2026-01-01npzs.tgz \
  '2026-01-01npzs/kata1-b28c512nbt-s12133626112-d5640204584/7EF8008BF98EAA0F837B453C347BD64A.npz' -C /tmp/npz_probe
# 注意：-C 必须放在成员名之后（GNU tar 的 -C 只作用于其后的成员，放错会解压到当前目录）

# 检查 npz 结构
/home/shimingzhe/stargo_env315t/bin/python -c "import numpy as np; d=np.load('/tmp/npz_probe/2026-01-01npzs/kata1-b28c512nbt-s12133626112-d5640204584/7EF8008BF98EAA0F837B453C347BD64A.npz'); [print(k, d[k].shape, d[k].dtype) for k in d.files]"
```

## 训练（来自 logs/train_*.log 的配置）

训练脚本尚不在本目录（TODO：确认代码位置后补充运行命令）。历史运行配置：

- 数据：`data_dir=data`，`max_files`（限制读取归档数，快速冒烟测试用，曾设为 2 → 49 样本），`val_fraction=0.1`，`val_interval=1`
- 优化：`batch_size=64`，`num_workers=4`，`pin_memory=True`，`epochs`（曾设 2），`learning_rate=1e-3`，`weight_decay=1e-4`，`warmup_epochs=5`，`cosine_lr_decay=True`，`seed=42`
- 模型：`feature_dim=512`，`alpha=0.3`，`device=cuda`
- 输出：`checkpoint_dir=checkpoints`（`checkpoint_interval=5`），`log_dir=logs`（`log_interval=100`），`resume_from` 支持断点续训
- 日志产物：`logs/train_YYYYMMDD_HHMMSS.log`（配置 + 进度）与 `logs/tb_YYYYMMDD_HHMMSS/`（TensorBoard events）

```bash
# 查看训练曲线
tensorboard --logdir logs
```

## 约定与注意事项

1. **不要把 data/、checkpoints/*.pt、日志提交 git**（`.gitignore` 已排除 `data/sgf/*.sgf`、`data/training/*.pt`、`checkpoints/*.pt`、`*.log`）。gitignore 中还预留了构建产物（`build/`、`*.o/*.so`、`stargo` 可执行文件——按技术栈决策，`stargo` 应为 Rust 推理引擎产物）与 `data/sgf/*.sgf`（职业棋谱，论文中用于 5 风格聚类预训练）。
2. **数据盘是外接存储（/run/media/...）**：157GB、每日归档 879MB，全量遍历或全量解压非常耗时且占用磁盘；优先用 `tar -tzf` 列表 + 单文件解压做探查。
3. 日志与论文中的模块命名（f_θ/g_φ/d_ψ、Titans、SG-MAS、LFCS、规则专家、元控制器）以 `论文.txt` 为权威定义；涉及论文概念时先读对应章节（架构 3.x、训练管线 4.x、SG-MAS 3.13、算法伪码第 6 章）。
4. 论文是概念性框架，数值阈值与具体超参"留待开源参考实现"——本目录的日志配置是当前实际使用的训练参数基线。
