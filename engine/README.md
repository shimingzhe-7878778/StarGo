# STARGO Training-Program Prototype (Rust)

> **English summary**: This is the Rust implementation of the STARGO architecture from [`../PAPER.md`](../PAPER.md). It contains the deterministic Go rule engine (legal moves, captures, ko, scoring), the KataGo-V7 input feature pipeline (22 spatial planes + 19 global features, including faithful ladder-search ports), the CNN+Swin backbone forward, hand-written backprop for the EI networks (f_θ / g_φ / d_ψ), the safetensors weight bridges verified element-wise against the Python trainer, and a standard **GTP play server** (`--gtp`) that lets any Go GUI (Sabaki, KaTrain, Lizzie, Q5GO) play against the exported model. The body of this README is in Chinese; see the root [`README.md`](../README.md) for the English quick start.

论文 `../PAPER.md`（*A Modular AI Game-Playing Architecture Based on Static
Frozen Backbone and Multi-Process Isolation for Computer Go*）中 STARGO 架构的
**Rust 训练程序原型**。

设计原则（用户指定）：
- **各个模块必须直接到位**：架构里出现的每个模块都有对应的 Rust 类型与真实
  输入/输出契约，模块之间的数据流全部接通。
- **简化逻辑 + 真实学习动力学**：神经计算用小线性/MLP 桩代替（不建 CNN+Swin、
  不自研 autodiff 框架、不上 GPU），但核心网络（f_θ、g_φ、d_ψ、路由）实现
  **手写反向传播 + SGD**（`Mlp::forward_train`/`backward_train`/`apply_update`），
  loss 随轮次真实下降；元控制器实现 Algorithm 8 元学习双环（内环即时反馈 RL +
  外环初始化更新，见下）；其余辅助模块（Titans、LoRA、规则专家）保留占位
  `step`。手写反传经 **f64 有限差分**单元测试严格校验。
- **数据交互真实**：`.tgz → .npz → .npy` 解析真实自博弈归档；围棋规则引擎
  （合法着/落子/提子/自杀/一点劫/位置超劫/比目·计点）与 D4 规范化 Zobrist
  哈希为真实实现。

## 构建与运行

```bash
cd engine
cargo build
# 用真实归档跑 3 轮（默认 data/2026-01-01npzs.tgz，流式读 4 个 npz = 184 样本）
cargo run -- --archive ../data/2026-01-01npzs.tgz --max-npz 4 --epochs 3
# 单元测试（围棋规则引擎 + Zobrist + npy 解析）
cargo test --lib
```

主要参数：`--archive/-a`、`--max-npz/-n`（0=全部）、`--epochs/-e`、`--lr`、
`--seed`、`--simulations/-s`。

## 目录结构

```
engine/src/
├── main.rs              # 入口：数据管线自检 + run_training
├── lib.rs               # 模块树
├── config.rs            # 命令行配置
├── rng.rs               # SplitMix64 确定性 PRNG
├── nn.rs                # 小线性/MLP（含手写反传+SGD）+ softmax/KL/MSE/BCE/Spearman/cosine
├── backbone.rs          # 主干本体：CNN(ResNet18风格)+Swin 冻结前向 + safetensors 加载 + --verify-backbone 黄金回放
├── types.rs             # 模块间数据流类型 + extract_raw_feature（真实字段→512维 F_final 契约）+ build_tree_state（树状态向量 128 维）
├── go/                  # 围棋核心（真实）
│   ├── board.rs         #   19×19 棋盘 / 361+提 着法空间 / 提子计数
│   ├── features.rs      #   KataGo V7 输入平面特征工程（Board → 22×361 平面，镜像 fillRowV7）
│   ├── ladders.rs       #   梯子搜索（镜像 board.cpp searchIsLadderCaptured 系列 + iterLadders，平面 14–17）
│   ├── rule_engine.rs   #   合法着、落子、提子、自杀、一点劫 + 位置超劫(PositionHistory)
│   ├── scoring.rs       #   比目(中国规则) / 计点(日本规则) + 死子 + 胜负判定
│   ├── zobrist.rs       #   D4 规范化 Zobrist 哈希 + raw_key(位置超劫)
│   └── game.rs          #   随机合法棋局生成器（推理路径的数据源）
├── data/                # 数据管线（真实）
│   ├── npy.rs           #   .npy 二进制解析（v1.0/v2.0，u1/i1/i2/f4）
│   ├── npz.rs           #   .npz（zip）成员解码
│   ├── tgz.rs           #   .tgz（tar+gzip）流式读取 .npz
│   ├── sample.rs        #   7 字段 → 类型化 Sample
│   └── dataset.rs       #   按归档组装训练批
├── modules/             # 全部神经模块（接口真实 / 计算简化 / 更新占位）
│   ├── backbone.rs      #   静态冻结混合主干（frozen，step 为空）
│   ├── titans.rs        #   Titans 长期记忆（§3.2：3 层/隐藏 512 ≈788K，惊喜度 + 动量门控校正）
│   ├── lora.rs          #   5 个 LoRA 风格分支 + 神经达尔文主义进化（占位）
│   ├── routing.rs       #   联邦路由（离线基 + 在线适配 + 路由头）
│   ├── search_policy.rs #   f_θ 搜索策略网络（§3.4：4 层/隐藏 256/输入 640，KL 训练）
│   ├── lookahead.rs     #   g_φ 前瞻网络（风格编码器 + 对手代理 + 规则引擎前瞻）
│   ├── decision.rs      #   d_ψ 决策网络（+ 主动预算协商）
│   ├── rule_expert.rs   #   规则专家合规门（自有路由头 §3.5.2.2，一票否决，离线冻结）
│   ├── fusion.rs        #   双层加权积融合 + DFPN 覆盖（DFPN 桩）
│   ├── meta_controller.rs#  元控制器（§4.5：4 层/隐藏 256；Algorithm 8 元学习双环 + 缓冲池 + PSI 收缩 + 熔断）
│   ├── hardware.rs      #   硬件适配器（cgroups/PSI 抽象，模拟）
│   ├── drift.rs         #   分布漂移监测（简化 Wasserstein + 学习率缩放）
│   ├── cognition.rs     #   认知校准（冻结评估器 + L_calib）
│   └── pipeline.rs      #   论文 §3.1 八层数据流拼接管线（PaperPipeline：可训练模块真实
│                        #     接线，LoRA/路由/规则专家门/元控制器/稀疏度/微观优化保留
│                        #     空接口透传不阻断数据流；stage trace 测试逐项断言论文层序）
├── search/
│   ├── mcts.rs          #   MCTS 空壳（f_θ 选择 + g_φ 规则引擎前瞻）
│   └── lfcs.rs          #   LFCS 无锁并发调度（公告板 + 钉住内存 + 看门狗）
└── training/
    ├── engine.rs        #   TrainingEngine：组装全部模块，驱动两条数据流
    ├── main_loop.rs     #   run_training：Algorithm 11 主环
    └── report.rs        #   每轮统计 + 运行报告
```

## 两条数据流（Algorithm 11）

1. **训练路径** `train_on_sample`（真实 npz 数据）：
   `特征(512) → backbone → Titans → LoRA → 组合 F_final → 路由权重`，然后
   f_θ/g_φ/d_ψ/路由 各自对样本标签算**真实 loss 并做真实 SGD 更新**
   （f_θ 用 KL、输入 = F_final(512) ⊕ 树状态向量(128)；g_φ 用混合 MSE、
   d_ψ 用 MSE、路由用交叉熵对齐分支胜率）；元控制器跑 Algorithm 8 内环
   （每样本：采样硬件任务→softmax 动作→即时反馈交叉熵更新 π_task）；
   规则专家/Titans/LoRA 保留占位 `step`。
2. **推理路径** `inference_pass`（合成规则引擎棋局的每个局面）：
   `局面 → 特征 → 路由 → LFCS 激活 → MCTS(f_θ 选择 + g_φ 前瞻) → 规则专家合规门
   → 融合 → d_ψ 决策 + 预算协商`。每轮开始前 MCTS 的 f_θ/g_φ
   副本从训练侧刷新；轮末规则引擎对合成棋局终局做**比目计分**并记入报告。
   **特征来源（2026-12-12 起）**：加载 `--backbone-weights` 时，局面经
   `go::features::board_to_planes_v7`（KataGo V7 22 平面语义，含
   `go::ladders` 忠实移植的梯子搜索平面 14–17）解码后走真实 CNN+Swin
   主干；未加载时保持 Linear 桩 + 粗特征。V7 移植的已知偏差（superko
   禁着集与 pass-alive 面积推理未移植）在 `features.rs` 头部注释逐条声明。

## 已知简化 / 待办

- 核心网络（f_θ/g_φ/d_ψ/路由）已做真实手写反传+SGD，loss 随轮次下降；
  **元控制器已实现 Algorithm 8 元学习基础版**（2026-12-12）：内环=即时反馈
  RL（每动作由自身物理后果做交叉熵强化/抑制，非累积回报策略梯度；softmax
  采样+温度衰减保底探索），外环=适应分数驱动的 π_meta 初始化更新（偏好空间
  漂移方向、仅动末层偏置）；缓冲池 PSI 收缩 δ=10% + 二级熔断；任务环境为
  α 种子化的确定性代理（真 cgroups 接入时只换 `task_state`）。其余辅助模块
  （Titans/LoRA/规则专家/认知校准）仍是占位 `step`。g_φ 的
  512 维原型特征（48 个真实字段零填充）对胜率的区分度有限，其 loss 会收敛到
  一个**特征信息地板**（非 bug，是特征表达上限）。
- **f_θ §3.4 剩余规格已落地（2026-12-12）**：γ_θ 边衰减小 MLP
  （Algorithm 3 line 5：输入 [depth, 子Q方差] → sigmoid 输出，EI 手写反传
  `train_decay`；`backprop_q` 实现 Q ← Q + (Γ·v − Q)/N）+ 深度一致性损失
  （Algorithm 3 line 17：λ_depth=0.1，全 362 维动作空间 MSE，softmax Jacobian
  手写梯度 `depth_consistency`；原型为逐深度项顺序 SGD 微步）。接线在
  `train_on_sample` 的 KL SGD 步之后（避免 forward_train 清零已累积梯度）。
  原型边界：树为单聚合边（q=0, n=1），depth/q_var 为根节点占位，待完整
  MCTS 树落地后换真实统计。
- **论文规格对齐（2026-12-06，跟进 776 行修订版）**：f_θ（§3.4：4 层 MLP/隐藏
  256/输入 640 = F_final(512) ⊕ 树状态(128)）、Titans（§3.2：3 层/隐藏 512）、
  元控制器（§4.5：4 层/隐藏 256，He 初始化防深栈爆炸）、规则专家自有路由头
  （§3.5.2.2）均已按规格落实；引擎参数 114K→1.91M，44 项单测全绿（含 rng
  溢出回归 2 项——`next_f32` 曾除 2^23 导致样本越界，已修）。
- **主干本体已落地（2026-12-12，主干桥 v1）**：`src/backbone.rs` 手写
  CNN（ResNet18 风格：7×7 stem + 4 stage BasicBlock + GAP + head）与
  Swin（patch_embed 2×2 / 窗口注意力 + rel-pos bias + 循环移位 + LayerNorm +
  GELU）的冻结前向，权重经 `trainer/export_backbone.py`（**BN 折叠进 conv**，
  折叠后模型即参考模型）导出 safetensors + 黄金平面向量 + 逐层调试向量；
  `--verify-backbone` 回放 **smoke 与 mini（25,398,392 参数 ≈ 论文 25.1M）
  均 PASS，max|Δ|≈1e-7**。训练路径经 `--backbone-weights <path>` 注入
  （`Sample::unpacked_planes` 解包 KataGo 位打包平面）；推理路径仍用 Linear
  桩（棋盘→22 平面特征工程未落地）。**mask 泄漏已修（2026-12-12，用户决策 A）**：`swin.py` 的
  `SwinEncoder.forward` 曾让 attn_mask 跨块持久（无移位块收到前一个移位块的
  mask，depth=4 的 block2 受影响），已改为标准 Swin 语义（逐块重置，无移位块
  mask=None），Rust 侧同步，双变体重导出复验 PASS。
- 学习率默认 0.1 是为小手写网络演示学习动力学调的；全尺寸 CNN+Swin 参考实现
  会用 ~1e-3 + Adam。
- `Mcts` 每轮从训练侧刷新 `f_θ/g_φ` 副本（原型做法）；正式版应共享同一份权重。
- LFCS 为单线程结构演示，真实无锁并行是延后优化。
- 硬件适配器的 cgroups/PSI 为模拟；按兼容优先级（本地 Linux → Windows → 其他）
  落实真实系统调用。
- 规则引擎已补全比目/计点、死子处理、位置超劫、提子计数；仍未实现的是**自动
  死子判定**（需双方确认，原型由调用方传入死子列表，随机棋局默认 `&[]`）与
  完整比目法争议处理（禁着/虚着等边界规则）。
- PyTorch 训练侧（`stargo_env315t`）与本 Rust 原型是两条独立路径；权重桥已打通
  （v0：safetensors 三头 + 黄金向量，见上方 Phase 2 任务①；v1：CNN+Swin 主干
  本体 + BN 折叠导出 + 黄金平面回放，2026-12-12）。

## 下一阶段（Phase 2 计划）

Phase 1（当前快照）已交付：全模块就位 + 真实数据管线 + 完整规则引擎（比目/计点/
超劫）+ 核心网络真实手写反传学习。Phase 2 按价值优先级推进：

1. **权重桥（PyTorch → Rust）**【最高优先，架构关键衔接点】—— **v0 已完成 ✅**
   - Python 侧：`trainer/export_weights.py` 用**手写 safetensors 编码器**（零新依赖）
     导出三个监督头（`policy_head`/`value_head`/`score_head`，均为
     `Sequential(Linear, ReLU, Linear)`，与 Rust `Mlp` 结构一一对应）+ 确定性黄金
     测试向量（`golden/trunk_input` 与三个头的 PyTorch 参考输出）。
   - Rust 侧：`engine/src/weights.rs` 实现 safetensors 解析器（F32/F64，形状/偏移
     校验）、`load_head()` 重建为 `Mlp`、`verify_bridge()` 回放黄金向量比对。
   - 验收：Python 导出的权重在 Rust 侧前向输出与 PyTorch 一致（容差
     `1e-4·(1+|ref|)`）。**实测 max|Δ| ≈ 5e-7（完整 512 维配置）/ 1.5e-7（smoke）**。
   - 运行：
     ```bash
     # 导出（完整模型；--smoke 用 tiny 配置快速验证）
     cd trainer && PYTHON_GIL=0 python export_weights.py
     # Rust 侧验证（exit 0 = 通过）
     cd engine && cargo run -- --verify-weights --weights ../checkpoints/stargo_heads.safetensors
     ```
   - **tensor 命名 schema**：`<head>.<module_index>.<weight|bias>`（沿用 PyTorch
     `state_dict` 名，如 `policy_head.0.weight` 形状 `[out, in]` 行主序）+
     `golden/*` 测试向量 + `__metadata__`（format/model/variant/维度/seed）。
   - 边界（诚实声明）：CNN+Swin **主干**尚未导出/加载——Rust 原型还没有主干对应
     物，主干桥随 Phase 2 后续任务落地；`--weights` 在正常训练模式下目前只报告
     加载结果，不注入数据流（f_θ 输入维 64 ≠ 头的 531）。
2. **g_φ 特征增强**：把 `scoreDistr` argmax 桶、`globalTarget` 更多维度、`policy`
   熵统计喂进 `extract_raw_feature`，突破当前 0.666 的特征信息地板。
3. **MCTS 权重共享**：用 `Arc`/引用让搜索侧与训练侧共享同一份 f_θ/g_φ，去掉每轮
   副本刷新。
4. **死子自动判定**：给规则引擎加"无两眼且无法做活"的死子识别，替代手工传入。
5. **LFCS 真实无锁并行**：用 `crossbeam`-风格公告板 + 线程池把单线程结构演示升级为
   真并行（按兼容优先级，先本地 Linux 验证）。

约定：权重导出格式定为 **safetensors**（跨语言、零拷贝、带 dtype/shape 元数据，
契合"本地→Windows→其他"的跨平台目标）；具体 tensor 命名 schema 在任务 1 中定义。

## GTP 对弈引擎（2026-12-13；同日升级为解耦 v2 契约）——对接 GUI 下棋、检验模型

训练侧导出的**解耦推理栈**（论文 §3.4/§4.3：冻结主干 + Titans + f_θ/g_φ/d_ψ
三模块，schema `decoupled-v2`）可以直接对弈：`--gtp` 模式在 stdin/stdout 上
实现标准 **GTP（Go Text Protocol）**，任何主流围棋 GUI（Sabaki / KaTrain /
Lizzie / Q5GO）都能连接。

### 模型产物（Python 侧两阶段训练 + 导出）

```bash
cd trainer
# 阶段 1（Pipeline 1 热身）：joint 训练主干+Titans+三头 → best.pt / interrupt.pt
bash train_gpu.sh                       # 或已有 joint 检查点则跳过

# 阶段 2（解耦）：冻结 joint 检查点的主干，四条独立 EI 管线训练
# f_θ / g_φ / StyleEncoder+OpponentProxy / d_ψ（梯度级隔离）
PYTHON_GIL=0 /home/shimingzhe/stargo_env315t/bin/python train_stargo.py \
    --mini --stage modules --modules-from ../checkpoints/gpu_run/best.pt \
    --data-dir ../data --checkpoint-dir ../checkpoints/gpu_run \
    --batch-size 512 --epochs 1

# 导出统一推理文件（joint 取 EMA 优先；modules 取五模块状态）
PYTHON_GIL=0 /home/shimingzhe/stargo_env315t/bin/python export_inference.py \
    --variant mini \
    --joint ../checkpoints/gpu_run/best.pt \
    --modules ../checkpoints/gpu_run/best_modules.pt
# → ../checkpoints/gpu_run/stargo_inference.safetensors
```

文件内含：BN 折叠后的 `cnn.*`/`swin.*`/`gate.*`/`swin_proj.*`、`titans.net.*`、
五模块 `f_theta.net.*` / `g_phi.net.*` / `d_psi.net.*` / `style_encoder.*` /
`opponent_proxy.*`（后两者为 §3.4.1 look-ahead 预训练产物，直接对弈路径暂不
消费，留给运行时搜索集成）、两组黄金向量（随机 + 真实规则编码全局特征输入）
及全部模块的 Python 参考输出；metadata 记录 `schema=decoupled-v2`、各模块
维度契约与来源检查点。

### Rust 侧验证与运行

```bash
cd engine
cargo build --release
# ① 推理桥验证：黄金 (planes, tree) 向量全链路回放 f_final→f_θ→g_φ→d_ψ（exit 0 = 通过）
./target/release/stargo --verify-inference \
    --inference-weights ../checkpoints/gpu_run/stargo_inference.safetensors
# ② GTP 服务器
./target/release/stargo --gtp \
    --inference-weights ../checkpoints/gpu_run/stargo_inference.safetensors
```

- **落子策略**：**d_ψ 决策层直接落子**（论文 §3.4 decision step：聚合搜索
  信息输出最终着法）——每手一次前向（mini release CPU 实测 ~260ms/手），
  对合法着点取 362 维 d_ψ logits 的 argmax。搜索树状态向量（128 维）在直接
  对弈路径为零填充——与训练占位一致（npz 无 MCTS 树状态），待运行时搜索
  集成后由活树填充。`pass` 默认被抑制（弱模型早期 pass 会过早终局），除非
  盘上无点可下；`--allow-pass` 可让引擎完全尊重网络的 pass logit。
- **每手 stderr 检验日志**：d_ψ top-3 与概率（落子依据）、f_θ top-3（搜索
  优先级对照）、g_φ value（执子方视角，clamp 到 [-1,1]）、推理耗时。
- **模块 I/O 不含 V7 全局特征**：论文的模块规格没有 global-features 通道，
  解耦栈只消费 22 空间平面（komi/规则编码不进模块输入——已知取舍，
  `go::globals` 模块保留给未来 look-ahead 集成）。
- **支持命令**：`protocol_version` / `name` / `version` / `known_command` /
  `list_commands` / `boardsize`(仅19) / `clear_board` / `komi` / `play` /
  `genmove` / `undo` / `showboard` / `final_score` / `quit`。
  `fixed_handicap` 暂不支持（让子棋请用 even games）。
- **坐标映射**（与训练数据严格一致）：GTP 顶点列字母（跳过 I）→ x，行号 r
  （1 = 底边）→ 内部 y = 19 − r，点索引 = y·19 + x——即 KataGo
  `NNPos::xyToPos` 的 pos，模型看到的棋盘方向与训练平面相同。
- **输入特征**：活棋盘 → `board_to_planes_v7`（22 空间平面，含梯子搜索；
  近五手着法平面 9–13 同时是 StyleEncoder 的历史输入源）。已知偏差
  （superko 禁着集、pass-alive 面积推理、spight-like 终局标志）见各模块
  头部注释。`go::globals::board_to_globals_v7`（19 维全局通道，KataGo V7
  语义）保留为已验证基础设施，供未来 look-ahead 集成使用。
- **计分**：`final_score` 用中国规则比目（面积法），无死子自动判定——
  pass 终局时死子通常已被提净，与训练报告同一约定。

### Sabaki 连接（推荐 GUI：MIT 许可、免费、专业）

1. Sabaki → 引擎设置 → 添加 GTP 引擎，名称 `stargo`，命令填：
   `/run/media/shimingzhe/Stargo/StarGo/STARGO/stargo/engine/target/release/stargo --gtp --inference-weights /run/media/shimingzhe/Stargo/StarGo/STARGO/stargo/checkpoints/gpu_run/stargo_inference.safetensors`
2. 新建 19×19 棋盘（komi 7.5），即可与模型对弈；引擎每手的候选分布/胜率
   估计在启动它的终端（stderr）里实时可见。
3. 对弈完的棋局可在 Sabaki 里存 SGF；想换更新的检查点，重跑
   `export_inference.py` 再重启引擎即可。
