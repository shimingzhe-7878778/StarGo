# NOTICE — 第三方声明

STARGO 以 MIT 许可开源（见 `LICENSE`，Copyright (c) 2026 STARGO Contributors）。
本项目在数据格式与加载逻辑上参考了以下第三方项目，按其许可证要求保留版权声明。

## KataGo

- **来源**: https://github.com/lightvector/KataGo
- **许可证**: MIT — Copyright 2025 David J Wu ("lightvector") and/or other
  authors of the content in this repository.（完整许可证文本见其仓库 `LICENSE`）
- **在本项目中的使用**:
  - `data/*.tgz` 自博弈训练数据为 KataGo 兼容的 `npzs` 流式格式
    （tar.gz 内嵌 `.npz`，字段含 `binaryInputNCHWPacked`、
    `policyTargetsNCMove`、`globalTargetsNC` 等，另有 STARGO 自定义扩展
    `valueTargetsNCHW`、`qValueTargetsNCMove`、842 维 `scoreDistrN`）。
  - `trainer/stargo/data/katago.py` 的平面解包逻辑参照 KataGo 的
    `unpackBinaryBoardFromBytes`（小端位打包，22 平面 × 46 字节 → 19×19）。
  - `trainer/stargo/data/tgz.py` / `dataset.py` 的归档布局与流式读取参照
    KataGo `npzs` 格式。
  - 以上实现均为 STARGO 按公开格式规范独立编写，未逐字拷贝 KataGo 源码；
    相关文件头部均已附 KataGo 版权与许可声明。
- **论文引用**: `论文.txt` 参考文献 [12]（D. J. Wu, "KataGo Go engine,"
  version 1.18, 2026）。

## 其他依赖

Python 侧（`trainer/`）与 Rust 侧（`engine/`）的第三方依赖（PyTorch、
numpy、sgfmill、anyhow、serde 等）各自保留其上游许可证，见
`requirements.txt` 与 `engine/Cargo.toml`。