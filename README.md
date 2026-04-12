# Stargo Go AI

Stargo is a high-performance Go AI engine featuring a dual-isolation tree architecture and quadruplet meta-reinforcement learning. It is designed for efficient training and inference on low-power Linux hosts.

## Features

- **Dual-Isolation Tree MCTS**: Advanced search algorithm for robust decision-making.
- **Quadruplet Meta-RL**: Four specialized modules (Search Optimizer, Auxiliary Manager, World Model, Hardware Adapter) for adaptive performance.
- **Centralized Training Loop**: Integrated self-play, policy network training, and model persistence.
- **Cross-Language Interop**: High-performance C++ backend with Python orchestration.

## Project Structure

```text
Stargo/
├── cpp/                # C++ Core Engine (MCTS, Neural Network, API)
│   ├── include/        # Header files
│   └── src/            # Implementation files
├── python/             # Python Training & Orchestration
│   ├── centralized_trainer.py  # Main training loop
│   ├── policy_network.py       # PyTorch Policy Network
│   └── self_play_trainer.py    # Self-play data generation
├── models/             # Trained Model Checkpoints
│   ├── policy/         # Policy Network weights (.pth)
│   ├── ags/            # AGS Evaluator weights (.bin)
│   └── meta_rl/        # Meta-RL module states
└── go_games/           # Generated SGF records and training data
```

## Prerequisites

- **OS**: Linux (Ubuntu 24.04 recommended)
- **Python**: 3.10+
- **C++ Compiler**: GCC 11+ or Clang 14+
- **Libraries**: PyTorch, NumPy, LibTorch

## Quick Start

### 1. Build the C++ Backend

```bash
cd cpp
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

### 2. Setup Python Environment

```bash
cd ../python
python3 -m venv .venv
source .venv/bin/activate
pip install torch numpy
```

### 3. Run Centralized Training

```bash
python centralized_trainer.py --model-name meta_policy_v1
```

## Configuration

Key parameters are located in `python/centralized_trainer.py`:

| Parameter | Description | Default |
| :--- | :--- | :--- |
| `GAMES_PER_ITERATION` | Self-play games per round | 10 |
| `EPOCHS_PER_ITERATION` | Policy training epochs | 5 |
| `BASE_MODEL_NAME` | Base model for resuming/migration | "" |

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
