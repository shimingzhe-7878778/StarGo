# QWEN.md — STARGO 项目工作目录说明

> **English note**: This file is the working-context document for AI coding agents operating in this repository (Qwen Code convention). It records project decisions, environment quirks (free-threaded Python 3.15 + `PYTHON_GIL=0`, external-disk data layout, KataGo npz field semantics) and the repository map — maintained in Chinese for the agent's context. Human readers should start with the root [`README.md`](README.md) and [`PAPER.md`](PAPER.md).

## 项目概述

本目录是 **STARGO**（模块化围棋 AI 系统）的工作目录（git 仓库，master 分支），包含 Rust 运行时原型、Python 训练侧、数据归档与日志。

- 项目规格定义在同目录的 `PAPER.md`（英文概念论文，**776 行，2026-12-05 大幅修订**）：*A Modular AI Game-Playing Architecture Based on Static Frozen Backbone and Multi-Process Isolation for Computer Go*。
- 架构核心：静态冻结的 CNN + Swin Transformer 混合主干（约 25M 参数，训练日志显示 25,106,944）+ 可独立训练（Expert Iteration，监督式）的 MCTS 神经模块：搜索策略网络 f_θ（**新版规格 §3.4：4 层 MLP、隐藏 256、输入 640 维 = F_final(512) ⊕ 搜索树状态向量(128)**）、前瞻评估网络 g_φ（混合监督：冻结评估器 + 规则引擎锚点）、决策网络 d_ψ；另有 5 个 LoRA 风格分支、Titans 长期记忆、规则专家合规门、元控制器与 LFCS 无锁并发调度。**SG-MAS 局内情景记忆章节已从新版论文移除**（原 §3.13），`engine/src/memory/` 亦已于 2026-12-06 按用户决策彻底移除（稀疏度检测的相似检索职能由 Titans 记忆库承接，论文 §3.9/Algorithm 3）。
- 源代码已在本仓库：`engine/`（Rust 运行时原型）+ `trainer/`（Python 训练侧，监督核心）。论文声明完整端到端实现将在录用后开源（MIT，见 `LICENSE`）。

## 目录结构

```
stargo/
├── PAPER.md              # 项目概念论文（架构规格，最重要参考，2026-12-05 修订为 776 行）
├── requirements.txt      # torch==2.15.0, torchvision==0.29.2, torchaudio==2.11.1, numpy, sgfmill==1.1.1
├── .python-version       # 指向 venv: /home/shimingzhe/stargo_env315t/bin/python
├── LICENSE               # MIT, STARGO Contributors
├── NOTICE.md             # 第三方声明（KataGo npzs 格式/加载器参考，MIT 版权保留）
├── QWEN.md               # 本文件
├── PROJECT_STATUS.md     # Phase 1 完成状态快照（2026-11-29）
├── engine/               # Rust 运行时原型（Cargo 工程，产物 `stargo`，见 engine/README.md）
├── trainer/              # Python 训练侧（监督核心，见 trainer/README.md）
│   ├── stargo/           #   包：config / losses / trainer / data(tgz,katago,dataset) / models(swin,model)
│   ├── train_stargo.py   #   训练 CLI（--smoke/--tiny/--mini、--lr-schedule、--resume…）
│   ├── export_weights.py #   权重桥导出（三头 + 黄金向量 → safetensors）
│   └── tests/            #   smoke_test.py / verify_full_model.py
├── data/                 # 每日自博弈数据归档（tgz），约 157GB，勿提交 git
├── checkpoints/          # 训练检查点（*.pt / *.safetensors 被 gitignore；含 mini_run/best.pt）
├── train/
│   └── frozen_backbone/  # 冻结主干检查点存放位置（当前为空）
├── logs/                 # train_*.log 文本日志 + tb_*/ TensorBoard events
└── KataGo/               # KataGo 源码本地克隆（用户 2026-12-19 放入，仅对照参考；已 gitignore，永不提交）
```

## 技术栈与环境

**技术栈决策（2026-11-14 初始，2026-11-21 更新，用户指定）**：
- 训练用 Python + PyTorch，**尽量用最新 Python 解释器**（当前为 3.15t 无 GIL 构建，前提 PyTorch 已适配——torch 2.15.0 起官方提供 cp315t wheel）。
- **所有运行时组件一律用 Rust**：推理、运行时权重更新（如 Titans 动态校正）、调度（LFCS 等）全部在 Rust 侧实现，推理/运行时路径不引入 Python。
- **兼容优先级：先本地（Linux x86_64 + NVIDIA CUDA）→ 再 Windows → 再其他硬件/软件平台**。选依赖时优先保证本地可用，其次确认 Windows wheel 存在，最后才考虑 ARM/macOS 等平台；不为次要平台牺牲本地性能。

**训练环境 venv**：`/home/shimingzhe/stargo_env315t/bin/python`（2026-11-21 建立并验证）
- Python **3.15.2 free-threading build（无 GIL）**，uv 托管（`uv python install 3.15t`）
- torch **2.15.0+cu132**（PyPI 默认 wheel 捆绑 CUDA 13.2 栈：cudnn 9.26 / nccl 2.30 / cublas 13.4 + triton 3.9.0）、torchvision 0.29.2、torchaudio 2.11.1、numpy 2.5.5、sgfmill 1.1.1
- GPU：NVIDIA GeForce RTX 5090 D v2（24GB，compute capability 12.0），CUDA 13.2 与驱动 **615.71.10**（CUDA UMD 13.4）兼容，已验证 matmul/Conv/Transformer 前向反向
- **显卡数据获取走驱动自带 NVML API（用户指令 2026-12-19）**：`trainer/stargo/gpu.py` 用 ctypes 直接绑定 `libnvidia-ml.so.1`（随驱动安装的系统库，**零新增 pip 依赖**；Windows 侧为 `nvml.dll`），提供驱动版本/设备名/显存 total-used-free/计算进程列表；`nvidia-smi` 子进程仅作最后回退。`train_gpu.sh` 预检已改走此模块（按文件路径直跑，不触发 stargo 包的 torch 导入）。trainer.py 内部的 `torch.cuda.memory_allocated/mem_get_info` 保持 torch（本就是 CUDA 驱动级调用，且含 NVML 看不到的进程内分配器状态）。依赖声明写在 `requirements.txt` 头部注释 + README 环境节
- ⚠️ **GPU 显存 ~23GB 被 llama-server 推理后端占用**（它是编码 Agent 自身的后端，**严禁 kill**）：空闲仅 ~0.7–1.4GB，完整/mini 模型目前都无法上 GPU 训练；训练用 `--device cpu`，GPU 训练需用户自行腾出显存后进行
- ⚠️ **运行训练脚本必须加 `PYTHON_GIL=0`（或 `-Xgil=0`）**：triton 3.9.0 的 C 绑定未声明 free-threading 安全，默认导入时会把整个解释器的 GIL 重新启用，无 GIL 特性失效；且运行中途切换 GIL 状态会引发 cuDNN 报错。triton 目前只有 3.9.0，无更新的补丁可升级，此环境变量是必须的。
- 旧 venv `/home/shimingzhe/stargo_env`（Python 3.12.14 + torch 2.13.0+cu130）暂保留作回退，确认新环境稳定后可删除。
- **跨平台 wheel 覆盖（torch 2.15.0）**：cp315 与 cp315t 均有 manylinux x86_64 / aarch64、win_amd64、macosx arm64 wheel——同一套"3.15t + torch 2.15.0"组合可平移到 Windows 与 ARM 平台（Windows 侧无 GIL 构建同样可用）。

- Rust 侧工程已建立为 **`engine/` Cargo 工程**（2026-11-22 起）：见下方"Rust 训练原型（engine/）"。按兼容优先级，目标平台顺序为 Linux x86_64 → Windows → 其他。
- 关键衔接点（权重桥）：**v0 已完成（2026-12-05，commit be22045）**——`trainer/export_weights.py` 手写 safetensors 编码器导出三头（policy/value/score，`Linear→ReLU→Linear` 与 Rust `Mlp` 一一对应）+ 黄金测试向量；`engine/src/weights.rs` 解析并重建，前向对齐实测 max|Δ|≈5e-7（容差 1e-4·(1+|ref|)）。tensor 命名 schema：`<head>.<module_index>.<weight|bias>`（PyTorch state_dict 名，`[out,in]` 行主序）+ `golden/*` + `__metadata__`。
- **主干桥 v1 已完成（2026-12-12）**：`trainer/export_backbone.py` 导出 CNN+Swin 主干（**BN 折叠进 conv**——冻结模型永远 eval 模式，折叠后的模型即参考模型，黄金向量自洽）+ 黄金平面向量 + 逐层调试向量；`engine/src/backbone.rs` 手写 CNN（ResNet18 风格 stem+4 stage+GAP+head）与 Swin（patch_embed/窗口注意力/rel-pos bias/循环移位/LayerNorm/GELU，A&S 7.1.26 erf）前向 + safetensors 加载 + `--verify-backbone` 回放。**smoke 与 mini（25,398,392 参数 ≈ 论文 25.1M 尺度）均 PASS，max|Δ|≈1e-7**。引擎接线：`--backbone-weights <path>` 注入训练路径（`Sample::unpacked_planes` 解包 KataGo 位打包平面，字节内大端、点 i→位 7−i%8）。**推理路径已打通（2026-12-12）**：`engine/src/go/features.rs::board_to_planes_v7` 把活棋盘解码为 KataGo **V7** 22 平面（镜像 `nninputs.cpp::fillRowV7`；V7 由数据 `globalInputNC` 19 维唯一确定），加载主干时 `inference_pass` 走真实 CNN+Swin，否则保持桩。**梯子搜索已忠实移植**（`engine/src/go/ladders.rs` 镜像 `board.cpp::searchIsLadderCaptured` 系列 + `iterLadders`，平面 14–17；增量链跟踪→按需 flood-fill、play/undo→克隆棋盘，语义等价；25000 节点预算/深度上限/双劫死 shortcut/非邻接剪枝/启发式排序全部按 C++ 原样）。剩余偏差（`features.rs` 头部逐条声明）：superko 禁着集未接入（仅一点劫）、面积平面用朴素 flood-fill（无 pass-alive 推理）。**同轮修复规则引擎真 bug**：`apply` 的一点劫检测条件曾为 `libs==2`（标准劫形下提子方只剩 1 气，`==2` 永不触发=所有真劫漏判），已按 KataGo `playMoveAssumeLegal` 改为 `libs==1` 并补规范劫形检测测试。NOTICE.md 已补 V7/梯子移植声明。**mask 泄漏已修（2026-12-12，用户决策 A）**：`swin.py` 的 `SwinEncoder.forward` 曾让 attn_mask 跨块持久（无移位块收到前一个移位块的 mask，depth=4 的 block2 受影响、标准 Swin 应传 None）——已改为逐块重置，Rust 侧同步标准语义，双变体重导出复验 PASS。

## Rust 训练原型（engine/）

`engine/` 是论文架构的 **Rust 训练程序原型**（`cargo build` 产物即 .gitignore 预留的 `stargo`）。原则：全部模块就位、模块间/数据间交互真实接通，神经计算用"简化逻辑"（小线性/MLP 桩，不建 CNN+Swin/autodiff/GPU），但**核心网络做真实手写反传+SGD**。

- **真实**：数据管线（`.tgz→.npz→.npy` 解析 7 字段）；围棋规则引擎（合法着/落子/提子/自杀/一点劫/**位置超劫**/**比目·计点计分**/提子计数）；D4 规范化 Zobrist 哈希；f_θ/g_φ/d_ψ/路由 手写反传 + 真实 loss（KL/MSE/交叉熵）随轮次下降；手写反传经 f64 有限差分单测严格校验。
- **简化/占位**：Titans/LoRA/规则专家/认知校准的 `step` 只计数（论文中本就离线冻结或延后）；MCTS 空壳（f_θ 选择 + g_φ 规则引擎前瞻，每轮从训练侧刷新副本）；LFCS 单线程结构演示；DFPN 覆盖桩；硬件 cgroups/PSI 模拟。
- **元控制器元学习基础版**（2026-12-12，跟进论文 2026-12-11 修订 §3.11/Algorithm 8）：内环=即时反馈 RL（每样本采样硬件任务 α~U[0.1,0.9]→π_task 复制自 π_meta→softmax 温度衰减采样动作→交叉熵强化/抑制，非累积回报）；外环=适应分数（反馈均值×紧配额放大）驱动 π_meta 偏好空间漂移更新（仅末层偏置）；缓冲池 PSI 收缩 δ=10%+二级熔断；任务环境为 α 种子化确定性代理（真 cgroups 接入只换 `task_state`）。同轮修复两处真 bug：`rng.next_f32` 除 2^23 溢出致样本越界（α=1.0065 超出 [0.1,0.9]，加 2 项回归测试）；深层 MLP 桩初始化爆炸（3→256×3→4 前向 ~5800 饱和 softmax，新增 `Mlp::new_he` He 初始化）。
- **两条数据流**（Algorithm 11）：训练路径消费真实 npz 特征与标签；推理路径用规则引擎生成的合成棋局驱动 MCTS→规则专家门→融合→d_ψ→LFCS，轮末规则引擎对终局比目计分入报告。
- **f_θ §3.4 剩余规格**（2026-12-12）：γ_θ 边衰减小 MLP（Algorithm 3 line 5，输入 [depth, 子Q方差]→sigmoid，EI 手写反传 `train_decay`）+ 深度一致性损失 L_depth（Algorithm 3 line 17，λ=0.1，全 362 维 MSE + softmax Jacobian 手写梯度 `depth_consistency`）；接线在 KL SGD 步后（防 forward_train 清零梯度），原型为单聚合边/根节点占位，待完整 MCTS 树。
- **论文规格对齐**（2026-12-06，跟进 776 行修订版）：f_θ = §3.4 规格（4 层 MLP/隐藏 256/输入 640 = F_final(512) ⊕ 树状态向量(128)，`build_tree_state` 归一化编码 N/平均Q/父访问/深度/子Q方差）；FEATURE_DIM 64→512（原型特征零填充对齐契约）；Titans 3 层/隐藏 512（~788K ≈ 论文 ~800K）；元控制器 4 层/隐藏 256（§4.5）；规则专家改用**自有**路由头激活 + 一票否决（§3.5.2.2，修复了用分支分数索引专家数组的越界隐患）。引擎参数 114K→1.91M。主干（CNN+Swin forward）本体仍是 Linear 桩，只对齐全局 I/O 契约。
- 运行：`cd engine && cargo run -- --archive ../data/2026-01-01npzs.tgz --max-npz 4`（默认 5 轮、lr 0.1）；权重桥验证：`cargo run -- --verify-weights --weights ../checkpoints/stargo_heads.safetensors`（exit 0=通过）；测试：`cargo test --lib`（75 项全绿）。详见 `engine/README.md`。
- **GTP 对弈引擎**（2026-12-13）：`trainer/export_inference.py` 从检查点（EMA 优先）导出统一推理文件（主干 BN 折叠 + Titans + 三头 + 黄金向量）；`engine/src/go/globals.rs` 移植 KataGo V7 的 19 维全局特征（语义经真实归档 `globalInputNC` 逐通道实证）；`engine/src/play/`（`mod.rs` PlayNet + `gtp.rs` GTP 服务器）实现 policy-head 直接落子的标准 GTP 对弈（`--gtp --inference-weights <path>`，`--verify-inference` 桥验证，release CPU ~260ms/手），可对接 Sabaki 等 GUI 检验模型。详见 `engine/README.md` "GTP 对弈引擎" 节。

## 数据格式（data/）

**归档命名**：`YYYY-MM-DDnpzs.tgz`，共 208 个（2026-01-01 → 2026-07-27，每日约 879MB，"npzs" 即 KataGo 系 npz 流式数据格式）。

**内部结构**（以 2026-01-01 为例）：

```
2026-01-01npzs/
├── kata1-b28c512nbt-s12133626112-d5640204584/   # 会话目录：节点名-哈希-s(搜索量)-d(深度)
└── kata1-b28c512nbt-s12163512064-d5648012427/   # 每天约 2 个会话目录，合计约 37000 个 .npz
```

**每个 .npz 含 N 条样本**（观察值 N=38），字段（均为 **KataGo npzs 原生格式**，语义已于 2026-12-06 逐行对照 KataGo master `cpp/dataio/trainingwrite.h`（权威字段文档）与 `python/katago/train/data_processing_pytorch.py`（官方加载器）核实）：

| 键 | 形状 | dtype | 说明 |
|---|---|---|---|
| `binaryInputNCHWPacked` | (N, 22, 46) | uint8 | 22 个二值棋盘平面，**字节内大端位序**（点 i → 位 7−i%8，`packBits`），与 numpy `unpackbits` 默认 bitorder 一致；361 位 + 7 位零填充 |
| `globalInputNC` | (N, 19) | float32 | KataGo 全局输入特征（19 维） |
| `policyTargetsNCMove` | (N, 2, 362) | int16 | 访问计数目标，362 = 361 点 + 提；**C0 = 当前回合策略目标，C1 = 下一回合**（非两玩家！）；空/零权重目标写为全 1 均匀 dummy |
| `globalTargetsNC` | (N, 64) | float32 | 全局目标（**v2 格式 64 通道**；KataGo 现行 v3 为 80 通道，官方加载器零填充）。C0-3 = 胜/负/无结果/分数（**执子方视角**）；C20 实际终局分数；C25-29 各目标权重；C36-40 历史掩码；C47 贴目；C51 回合号；C60 访问数；C63 格式版本 |
| `scoreDistrN` | (N, 842) | int8 | 分数分类分布：842 = 2×361 + 2×60 桶（EXTRA_SCORE_DISTR_RADIUS=60），峰桶 =100（百分比）其余 0；整数贴目可分裂到相邻两桶 |
| `valueTargetsNCHW` | (N, 5, 19, 19) | int8 | 空间价值目标：C0 终局归属 [-1,1]、C1 归属-面积差、C2-3 未来棋盘、**C4 终局目数 territory [-120,120]**（均执子方视角；对应权重为 0 时全 0） |
| `qValueTargetsNCMove` | (N, 3, 362) | int16 | Q 值目标：C0 = winloss×32000、C1 = score×60、C2 = visits |

> 注：旧版本文档曾称 `valueTargetsNCHW`/`qValueTargetsNCMove`/`scoreDistrN` 为"本项目自定义扩展"——**有误**，三者均为 KataGo 原生字段（见上）。STARGO 训练侧的取值约定：policy 目标用 C0（当前回合）；value 标量目标优先 `globalTargetsNC` C0−C1（胜−负），缺失时回退 `valueTargetsNCHW` C4 均值/120。对照测试：`trainer/tests/test_katago_loader.py`（以 KataGo `packBits` 移植为 ground truth 做往返验证）。

**常用数据操作命令**：

```bash
# 列出某日归档内容
tar -tzf data/2026-01-01npzs.tgz | head

# 只解压单个 npz（避免全量解压 879MB）
mkdir -p /tmp/npz_probe && tar -xzf data/2026-01-01npzs.tgz \
  -C /tmp/npz_probe \
  '2026-01-01npzs/kata1-b28c512nbt-s12133626112-d5640204584/7EF8008BF98EAA0F837B453C347BD64A.npz'
# 注意：-C 必须放在成员名之前（GNU tar 的 -C 只作用于其后出现的成员；
# 2026-12-13 实测：-C 放成员名之后会静默解压到当前目录，污染仓库根）

# 检查 npz 结构
/home/shimingzhe/stargo_env315t/bin/python -c "import numpy as np; d=np.load('/tmp/npz_probe/2026-01-01npzs/kata1-b28c512nbt-s12133626112-d5640204584/7EF8008BF98EAA0F837B453C347BD64A.npz'); [print(k, d[k].shape, d[k].dtype) for k in d.files]"
```

## 训练（trainer/ Python 训练侧）

监督核心训练程序在 `trainer/`（详见 `trainer/README.md`），消费 `data/` 真实归档（KataGo npz 解析 + 目标归一化）。模型配置三档：

- `--smoke` / `--tiny`：tiny 模型（871K 参数，管线验证用，CPU 秒级）
- `--mini`：**论文尺度真实训练最简原型**——`ModelConfig.mini()`（cnn_base=88 + swin_dim=256 → 主干 25.40M ≈ 日志 25,106,944；feature_dim=512、Titans 隐藏 512、三头 531→512→362/1/842），总 27.64M
- 不带标志：完整 150.5M 模型（超出论文尺度，留作参考实现）

学习率调度：默认 `polynomial`（**论文 §4.1 新规格**：η_t = η_0/(1+t)，Robbins-Monro 收敛）；`--lr-schedule cosine` 回退旧日志基线（warmup+cosine）。优化器 AdamW（wd 1e-4），每 epoch 验证 + best.pt 检查点 + `--resume` 断点续训。

**两阶段解耦训练（2026-12-13，论文 §3.4/§4.3 落地）**：`--stage joint`（默认，Pipeline 1 热身：主干+Titans+三头单体训练，即现有全量 GPU 跑法）与 `--stage modules`（解耦：`--modules-from <joint检查点>` 载入并**冻结**主干+Titans，四条独立 EI 管线各持自己的 AdamW 优化器训练 **f_θ**（SearchPolicy，640=F_final⊕树状态128 零填充占位→256×3→362，KL(C0 访问频次)）、**g_φ**（LookaheadValue，F_final→1，混合监督 L_outcome(win-loss TD) + λ_frozen·L_frozen(快照，`--gphi-snapshot` 未提供时禁用) + λ_anchor·L_anchor(C4 地域差软锚点，掩码排除全零样本)）、**StyleEncoder+OpponentProxy**（§3.4.1 look-ahead 预训练：2 层 Transformer/128/4 头吃 planes 9–13 近五手→z(64)，FiLM 条件 6 层残差 MLP→π_proxy(KL C1)+v_proxy(MSE 反视角)）、**d_ψ**（DecisionNet，644=F_final⊕tree⊕4 维 detached 聚合→362，KL(C0)）——梯度级隔离靠 no_grad 主干 + detach 聚合 + 不相交参数图）。产物 `best_modules.pt`/`modules.pt`/`modules_interrupt.pt`（含 4 份优化器状态，Ctrl+C 精确保存）。导出走 `export_inference.py --joint <joint.pt> --modules <modules.pt>`（schema `decoupled-v2`：折叠主干+Titans+五模块+黄金向量；style/proxy 随文件导出但对弈路径暂不消费，留给运行时 look-ahead 集成）。Rust 侧 `play/mod.rs` PlayNet v2 按 metadata 契约校验（f_θ 4 层 640→362、g_φ 512→1、d_ψ 644→362），`--gtp` 落子改为 **d_ψ argmax**（论文 decision step），stderr 日志输出 d_ψ/f_θ top-3 + g_φ value；**旧 v1 三头导出文件会被 schema 校验拒绝**（用户决策：直接替换，不留兼容补丁）。测试：`trainer/tests/test_decoupled.py`（31 项）+ engine 77 项全绿；E2E 实测 joint→modules→导出→`--verify-inference` 全 PASS（d_ψ max|Δ|≈1e-6）→GTP 自对弈正常。已知偏差（均已在代码注释声明）：树状态 128 维零填充（npz 无 MCTS 树状态）、风格编码器只见近五手（论文 N=20–30 受数据限制）、决策翻转标签延后（需活树）、模块 I/O 不含 V7 全局特征（论文模块规格无此通道，komi 不敏感是已知取舍）。

**增广策略（用户决策 2026-12-11 纠正 12-06，硬约束）**：训练集做 **D4 对称增广**（翻转+旋转，50% 概率随机 8 个对称之一；policy 目标 361 点同步变换，pass 元素不动），验证集不增广。**明确不做**：包括但不限于"哈希推广"和"局部匹配"在内的任何其他增广。实现：`dataset.py apply_random_symmetry()`（`np.rot90(axes=(1,2))` 保证平面与 policy 一致；保留 `apply_mirror_flip` 别名向后兼容）；测试：`tests/test_augmentation.py`（6 项全过）。

```bash
cd trainer
# 真实训练最简原型（mini + 真实数据；GPU 显存被占时用 cpu）
PYTHON_GIL=0 /home/shimingzhe/stargo_env315t/bin/python train_stargo.py \
  --mini --device cpu --data-dir ../data --max-files 2 --max-npz 8 \
  --epochs 3 --batch-size 16 --lr 3e-3 --warmup-epochs 0 \
  --checkpoint-dir ../checkpoints/mini_run

# 导出已训练头 → safetensors（权重桥；不带 --checkpoint 则导出随机初始化头）
PYTHON_GIL=0 /home/shimingzhe/stargo_env315t/bin/python export_weights.py \
  --variant mini --checkpoint ../checkpoints/mini_run/best.pt \
  --out ../checkpoints/stargo_heads_mini.safetensors

# Rust 侧前向对齐验证（exit 0 = 通过）
cd ../engine && cargo run -- --verify-weights --weights ../checkpoints/stargo_heads_mini.safetensors
```

历史运行配置（logs/train_*.log，旧训练脚本在别处运行时的基线，供参考）：`batch_size=64`，`learning_rate=1e-3`，`weight_decay=1e-4`，`warmup_epochs=5`，`cosine_lr_decay=True`，`seed=42`，`feature_dim=512`，`alpha=0.3`，`device=cuda`；日志产物 `logs/train_*.log` + `logs/tb_*/`（`tensorboard --logdir logs` 查看）。

## 约定与注意事项

1. **不要把 data/、checkpoints/*.pt、日志提交 git**（`.gitignore` 已排除 `data/sgf/*.sgf`、`data/training/*.pt`、`checkpoints/*.pt`、`*.log`）。gitignore 中还预留了构建产物（`build/`、`*.o/*.so`、`stargo` 可执行文件——按技术栈决策，`stargo` 应为 Rust 推理引擎产物）与 `data/sgf/*.sgf`（职业棋谱，论文中用于 5 风格聚类预训练）。
2. **数据盘是外接存储（/run/media/...）**：157GB、每日归档 879MB，全量遍历或全量解压非常耗时且占用磁盘；优先用 `tar -tzf` 列表 + 单文件解压做探查。
3. 日志与论文中的模块命名（f_θ/g_φ/d_ψ、Titans、LFCS、规则专家、元控制器）以 `PAPER.md` 为权威定义；涉及论文概念时先读对应章节（架构 3.x、训练管线 4.x、算法伪码第 5 章）。**SG-MAS 已彻底移除**（2026-12-05 论文修订删除原 §3.13；2026-12-06 engine 代码与文档同步清理，模块数 16→15）；`PROJECT_STATUS.md` 为 Phase 1 历史快照，保留原记录并加移除注记。
4. 论文是概念性框架，数值阈值与具体超参"留待开源参考实现"——本目录的日志配置是当前实际使用的训练参数基线。
5. **KataGo 源码参考（用户决策 2026-12-19）**：仓库根 `KataGo/` 是用户克隆的 KataGo 官方源码（`.gitignore` 已排除，永不提交），作对照阅读参考——训练/续训逻辑参考其 `python/train.py`（checkpoint 持久化 `train_state`/`global_step_samples`、恢复时按文件粒度跳过已消费数据）、数据格式参考其 `cpp/dataio/trainingwrite.h` 与 `python/katago/train/data_processing_pytorch.py`。参考声明与 **AI 辅助开发声明**（部分代码/测试/文档由 Qwen Code 辅助完成，贡献者审核采纳）均已写入 `NOTICE.md` 与 `README.md` 的 License & attribution 节——今后新增对外文档时保持这两处声明同步。
