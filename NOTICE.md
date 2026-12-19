# NOTICE — Third-Party Attributions

> **English summary**: STARGO is MIT-licensed. It reads KataGo's `npzs` self-play training-data format and mirrors KataGo source semantics for the V7 input features (22 spatial planes, 19 global features), ladder capture search, and the GTP wire protocol. KataGo is MIT-licensed (© David J Wu "lightvector" and/or other authors); all ported logic was independently written by STARGO against the public format spec — no verbatim KataGo source copying. The detailed per-file attribution below is kept in Chinese; key claims are mirrored here in English.

STARGO 以 MIT 许可开源（见 `LICENSE`，Copyright (c) 2026 STARGO Contributors）。
本项目在数据格式与加载逻辑上参考了以下第三方项目，按其许可证要求保留版权声明。

## KataGo

- **来源**: https://github.com/lightvector/KataGo
- **许可证**: MIT — Copyright 2025 David J Wu ("lightvector") and/or other
  authors of the content in this repository.（完整许可证文本见其仓库 `LICENSE`）
- **在本项目中的使用**:
  - `data/*.tgz` 自博弈训练数据为 KataGo 兼容的 `npzs` 流式格式
    （tar.gz 内嵌 `.npz`，字段含 `binaryInputNCHWPacked`、
    `policyTargetsNCMove`、`globalTargetsNC`、`valueTargetsNCHW`、
    `qValueTargetsNCMove`、842 维 `scoreDistrN`——均为 KataGo 原生字段，
    语义已逐行对照其 `cpp/dataio/trainingwrite.h` 核实）。
  - **V7 输入平面特征工程（2026-12-12）**：`engine/src/go/features.rs` 的
    `board_to_planes_v7` 参照 KataGo `cpp/neuralnet/nninputs.cpp` 的
    `NNInputs::fillRowV7`（22 空间平面 + 19 全局特征的 V7 特征集，由数据
    `globalInputNC` 19 维唯一确定）移植平面语义；梯子特征（平面 14–17）由
    `engine/src/go/ladders.rs` 参照 KataGo `cpp/game/board.cpp` 的
    `searchIsLadderCaptured` / `searchIsLadderCapturedAttackerFirst2Libs` /
    `playMoveAssumeLegal` 及 `nninputs.cpp` 的 `iterLadders` 忠实移植
    （增量链跟踪改为按需 flood-fill、play/undo 记录改为克隆棋盘，语义等价）；
    superko 禁着集与 pass-alive 面积推理未移植，偏差已在 `features.rs`
    头部注释中逐条声明。
  - **V7 全局特征与 GTP 协议（2026-12-13）**：`engine/src/go/globals.rs` 的
    `board_to_globals_v7` 移植 KataGo `cpp/neuralnet/nninputs.cpp`
    `fillRowV7` 尾部的 19 维全局通道语义（近五手 pass 标志、selfKomi/20、
    劫/自杀/计点/tax 规则编码、encore/加倍 Advantage/button、komi 奇偶
    三角波）；`currentSelfKomi` / `passWouldEndPhase` 语义对照
    `cpp/game/boardhistory.cpp`，GTP 顶点解析对照 `cpp/game/board.cpp`
    `Location::tryOfString`（行号 1 = 底边 → 内部 y = 19 − 行号），
    `engine/src/play/gtp.rs` 的响应线格式（`= text` / `? error` / 多行
    header 形式 / id 回显）对照 `cpp/command/gtp.cpp`。全局通道的规则编码
    与 komi 取值已用训练归档（2026-01-01/02-15/04-01/06-20/07-27）的
    `globalInputNC` 真实值逐通道实证核对；与完整 KataGo 参考的偏差
    （spight-like 终局、让子/平局调整项）已在模块头部注释声明。
  - `trainer/stargo/data/katago.py` 的平面解包、目标归一化参照 KataGo 的
    格式定义与官方加载器（见下"逐行对照"）。
  - `trainer/stargo/data/tgz.py` / `dataset.py` 的归档布局与流式读取参照
    KataGo `npzs` 格式。
  - **逐行对照（2026-12-06，git 浅克隆 KataGo master 核实）**：
    `cpp/dataio/trainingwrite.h`（权威字段/通道文档）、
    `cpp/dataio/trainingwrite.cpp`（`packBits`：字节内大端位序打包）、
    `python/katago/train/data_processing_pytorch.py`（官方
    `np.unpackbits(packed, axis=2)` 默认大端位序加载器 `read_npz_training_data`）、
    `python/add_kata_selfplay_meta_to_npzs.py`（标准键集）。对照中发现并修正了
    STARGO 加载器的位序（little→big）与 policyTargetsNCMove 双通道语义
    （C0=当前回合 / C1=下一回合，非两玩家均值）两处 bug；
    `trainer/tests/test_katago_loader.py` 以 KataGo `packBits` 的移植为
    ground truth 做往返一致性验证。
  - 以上实现均为 STARGO 按公开格式规范独立编写，未逐字拷贝 KataGo 源码；
    相关文件头部均已附 KataGo 版权与许可声明。
  - **训练/续训逻辑参考（2026-12-19）**：`trainer/stargo/trainer.py` 的
    检查点与断点续训设计（`save_checkpoint` / `--resume` / EMA 验证）
    对照阅读了 KataGo 官方 `python/train.py` 的 checkpoint 机制
    （`train_state` 持久化 `global_step_samples` 等进度计数、恢复时按
    文件粒度跳过已消费数据、不做到样本级精确跳读）与
    `python/katago/train/` 下的数据处理/训练循环辅助模块。STARGO 的
    实现（样本级精确续训、mmap 流式归档管线）为独立编写，仅借鉴其
    "检查点记录消费进度 + 恢复时避免重复消费" 的设计思想。
    KataGo 源码以本地克隆形式存于仓库根 `KataGo/`（已加入
    `.gitignore`，永不提交），仅作对照参考。
- **论文引用**: `PAPER.md` 参考文献 [12]（D. J. Wu, "KataGo Go engine,"
  version 1.18, 2026）。

## AI 辅助开发声明

本项目部分代码、测试与文档由 AI 编程助手（Qwen Code）辅助完成，包括：
Rust 规则引擎与特征移植、Python 训练管线（数据加载、检查点、自动批
大小标定、NVML 显存遥测）、权重桥导出与验证工具，以及本说明文档的
撰写与修订。所有 AI 辅助产出均由 STARGO 贡献者审核、测试并采纳；
项目整体的设计决策、架构与取舍以贡献者为准，代码以 MIT 许可发布
（见 `LICENSE`）。

## 其他依赖

Python 侧（`trainer/`）与 Rust 侧（`engine/`）的第三方依赖（PyTorch、
numpy、sgfmill、anyhow、serde 等）各自保留其上游许可证，见
`requirements.txt` 与 `engine/Cargo.toml`。