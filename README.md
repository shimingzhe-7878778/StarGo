# STARGO — Modular Computer-Go AI

> A modular game-playing architecture that replaces handcrafted MCTS search
> rules with independently trainable neural modules, built on a static frozen
> CNN+Swin backbone. Full specification: [`PAPER.md`](PAPER.md) (concept
> paper, English).

STARGO is a research prototype of a computer-Go system in which the classical
UCT formula and its hand-tuned ingredients are progressively replaced by
neural components trained under an Expert Iteration (EI) pipeline:

| Module | Role |
|---|---|
| **Frozen backbone** | Static CNN + Swin Transformer hybrid (~25M params) extracting board features `F_final` (512-dim) |
| **Search policy f_θ** | 4-layer MLP (640-dim input = `F_final` ⊕ 128-dim tree-state vector) producing move-priority distributions over MCTS candidates |
| **Look-ahead g_φ** | Hybrid-supervised evaluator anchored by the deterministic rule engine |
| **Decision d_ψ** | Aggregates search information and negotiates compute under uncertainty |
| **Rule engine** | Deterministic Go legality/capture/ko/scoring logic in Rust — the hard guarantee layer |
| **Titans memory** | Lightweight long-term memory MLP (learnable slow weights) |
| **Meta-controller** | Two-loop (inner RL / outer adaptation) hardware-aware scheduling policy |

## Repository layout

```
PAPER.md              project specification / concept paper (authoritative)
engine/               Rust runtime: rule engine, MCTS scaffold, training
                      driver, weight bridges, GTP play server
  src/go/             board, rules, V7 input features, ladders, globals, scoring
  src/play/           PlayNet (full inference model) + GTP server
  src/modules/        neural module prototypes (f_θ, g_φ, d_ψ, Titans, ...)
  src/training/       Algorithm-11 training loop
trainer/              Python training side (supervised core, PyTorch)
  stargo/             model / losses / KataGo-format data pipeline
  train_stargo.py     training CLI
  train_gpu.sh        full-data GPU training launcher (auto batch calibration,
                      EMA, gradient clipping, mid-epoch checkpoints)
  export_*.py         safetensors weight exports (heads / backbone / inference)
NOTICE.md             third-party attributions (KataGo data format & references)
LICENSE               MIT
```

## Quick start

### Training (Python / PyTorch)

Consumes KataGo-format self-play archives (`data/*.tgz`, not included).

```bash
cd trainer
bash train_gpu.sh            # full-data GPU run; logs tee'd to logs/
bash train_gpu.sh resume     # resume from the latest checkpoint (interrupt-safe)
```

The launcher auto-calibrates the batch size to fill the VRAM target, runs
weight EMA (KataGo-style) and gradient clipping, and saves resumable
checkpoints mid-epoch (Ctrl+C or crash safe).

The decoupled stage (paper §4.3: four independent EI pipelines on the frozen
trunk — f_θ / g_φ / style+proxy / d_ψ) has a guided master script that lists
every pipeline (trainable ones plus the retained empty interfaces), walks the
user through picking one and filling the checkpoint path, and can run a
hermetic CPU smoke check (forward + backward with gradient-isolation
assertions, no data or checkpoints touched):

```bash
python train_modules.py --list                      # enumerate all pipelines
python train_modules.py                             # guided mode: pick → path → launch
python train_modules.py --module f_theta --smoke    # hermetic smoke check
```

### Play against the model (Rust / GTP)

Two-stage workflow (paper §4.3): the `joint` warmup trains backbone+Titans
(Pipeline 1); the `modules` stage freezes that trunk and trains the decoupled
f_θ / g_φ / StyleEncoder+OpponentProxy / d_ψ pipelines with isolated
gradients. Then export and play:

```bash
cd trainer
# stage 2: decoupled module pipelines on top of the joint checkpoint
PYTHON_GIL=0 python train_stargo.py --mini --stage modules \
    --modules-from ../checkpoints/gpu_run/best.pt \
    --data-dir ../data --checkpoint-dir ../checkpoints/gpu_run --epochs 1
# export the unified decoupled-v2 inference file (EMA weights preferred)
PYTHON_GIL=0 python export_inference.py --variant mini \
    --joint ../checkpoints/gpu_run/best.pt \
    --modules ../checkpoints/gpu_run/best_modules.pt
cd ../engine
cargo run --release -- --verify-inference \
    --inference-weights ../checkpoints/gpu_run/stargo_inference.safetensors   # bridge check
cargo run --release -- --gtp \
    --inference-weights ../checkpoints/gpu_run/stargo_inference.safetensors   # GTP server
```

Move selection is d_ψ-direct (the paper's decision step; one forward per move,
~0.26 s on CPU for the mini model); per-move d_ψ/f_θ top candidates and the
g_φ value estimate are logged to stderr. See [`engine/README.md`](engine/README.md)
for details (Chinese with English summaries).

### Tests

```bash
cd engine && cargo test --lib        # 75 unit tests (rule engine, features, bridges, GTP)
cd trainer && python tests/smoke_test.py
```

## Environment notes

- Training: Python 3.15 free-threaded + PyTorch 2.15 (CUDA); run with
  `PYTHON_GIL=0` (required by the triton 3.9.0 binding on free-threading).
- GPU telemetry uses the NVIDIA driver's own NVML management API
  (`trainer/stargo/gpu.py`, bound via ctypes to `libnvidia-ml.so.1` — a system
  dependency shipped with the driver, no extra pip package; tested on driver
  615.71.10 / RTX 5090 D v2). `nvidia-smi` is only a last-resort fallback.
- Runtime/inference: pure Rust (`engine/`), no Python on the play path.
- Compatibility priority: Linux x86_64 + NVIDIA CUDA first, then Windows.

## License & attribution

MIT — see [`LICENSE`](LICENSE). This project reads and mirrors the KataGo
`npzs` training-data format, references KataGo source for feature semantics
and (for the checkpoint/resume design) its official `python/train.py`
training loop; KataGo is MIT-licensed (© David J Wu and contributors).
Parts of this codebase were developed with the assistance of AI coding
agents (Qwen Code); all AI-assisted output is reviewed, tested, and adopted
by the STARGO contributors. Full attribution: [`NOTICE.md`](NOTICE.md).