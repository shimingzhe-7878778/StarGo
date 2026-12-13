#!/usr/bin/env bash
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

# STARGO 真实 GPU 训练脚本（mini 论文尺度 ~27.6M 模型）
#
# 用法:
#   bash trainer/train_gpu.sh            # 从头训练（默认全量数据：所有归档 × 所有 npz）
#   bash trainer/train_gpu.sh resume     # 断点续训（自动选最新检查点：
#                                        #   interrupt.pt / epoch_N.pt / best.pt 按 mtime 取最新）
#
# Ctrl+C 中断: Python 侧捕获 KeyboardInterrupt → 保存 interrupt.pt
#   （精确到 epoch 内批次位置：权重 + 优化器状态 + batches_done + best_val）
#   → 退出码 130；本脚本识别 130 后提示用 resume 续训，不会误报"训练失败"。
#   另有 epoch 内周期保存（CHECKPOINT_BATCHES，默认每 500 批次存一次），
#   崩溃/断电同样可续——哪怕只训练一小时也必有可用检查点。
#   续训时已消费批次以"重读跳过"方式回放（只读数据，不做训练计算）。
#
# 产出（全部按本脚本约定，勿改路径）:
#   检查点:   checkpoints/gpu_run/best.pt + epoch_N.pt + interrupt.pt（每 epoch 落盘，可续训）
#   训练日志: logs/train_gpu_<时间戳>.log                （tee 实时落盘，重启不丢）
#   权重导出: checkpoints/gpu_run/stargo_heads.safetensors
#   桥验证:   训练完成后自动跑 Rust --verify-weights（exit 0 = 通过）
#
# 注意:
#   - 必须 PYTHON_GIL=0（triton 3.9.0 未声明 free-threading 安全）
#   - 运行前需自行腾出 GPU 显存（llama-server 占用 ~23GB 时无法训练）
#   - 数据从外接盘流式读取（tgz 解压是 CPU 活），num_workers 已调高

set -euo pipefail

# ---------- 配置区（按需修改） ----------
EPOCHS=${EPOCHS:-10}              # 训练轮数
MAX_FILES=${MAX_FILES:-0}         # 使用的日归档数（0=全部归档——全量数据）
MAX_NPZ=${MAX_NPZ:-0}             # 每归档取前 N 个 npz（0=全部）
VAL_MAX_NPZ=${VAL_MAX_NPZ:-20}    # 验证集每归档取前 N 个 npz（0=全部）。
                                  # 全量训练时验证集单独设上限：否则每 epoch 验证
                                  # 要多读 ~30GB 外接盘，比训练本身还痛。
BATCH_SIZE=${BATCH_SIZE:-64}      # auto-batch 开启时仅作探测起点，最终值由显存校准决定
VRAM_TARGET_GB=${VRAM_TARGET_GB:-20}  # 显存目标（尽量吃满 ~20GB；实际取 min(目标, 空闲×0.92)）
MAX_BATCH=${MAX_BATCH:-0}         # auto-batch 上限（0=不限；如 512 = 换取 ~3.4 倍优化步数/epoch）
LR=${LR:-3e-3}                    # 峰值学习率（polynomial: eta_0/(1+t)）
CHECKPOINT_BATCHES=${CHECKPOINT_BATCHES:-500}  # epoch 内每 N 批次存一次 interrupt.pt（0=关闭）
MAX_GRAD_NORM=${MAX_GRAD_NORM:-1.0}            # 全局梯度范数裁剪（0=关闭）
EMA_DECAY=${EMA_DECAY:-0.9999}                 # 权重 EMA 衰减率（0=关闭；验证与 best.pt 用 EMA 权重）
# CPU 并行度：自动探测总核心数 - 2（留 2 核给主进程/系统；瓶颈在外接盘解压）
WORKERS=${WORKERS:-$(( $(nproc) - 2 ))}
RESUME=${1:-}                     # "resume" = 断点续训
# ----------------------------------------

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
PYTHON=/home/shimingzhe/stargo_env315t/bin/python
CKPT_DIR="$REPO_ROOT/checkpoints/gpu_run"
LOG_DIR="$REPO_ROOT/logs"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$LOG_DIR/train_gpu_$STAMP.log"

mkdir -p "$CKPT_DIR" "$LOG_DIR"

ARCHIVE_COUNT=$(ls "$REPO_ROOT/data"/*.tgz 2>/dev/null | wc -l)

echo "=== STARGO GPU 训练 ==="
echo "模型:     mini（论文尺度，主干 ~25.4M，总 27.6M）"
if [ "$MAX_FILES" -eq 0 ]; then
    echo "数据:     全部 $ARCHIVE_COUNT 个归档 × 每归档全部 npz（val 取最后 10% 归档）"
    echo "          ⚠ 全量 ≈ ${ARCHIVE_COUNT}×879MB 外接盘流式解压，单 epoch 以天计；"
    echo "            随时 Ctrl+C 会存 interrupt.pt，用 resume 续训即可。"
else
    echo "数据:     前 $MAX_FILES 个归档（共 $ARCHIVE_COUNT 个）"
fi
if [ "$MAX_NPZ" -gt 0 ]; then
    echo "          每归档取前 $MAX_NPZ 个 npz"
fi
echo "验证集:   每归档最多 $VAL_MAX_NPZ 个 npz（0=不限）"
echo "训练:     $EPOCHS epoch, batch 自动校准至 ${VRAM_TARGET_GB}GB 显存目标, lr $LR (polynomial), grad-clip $MAX_GRAD_NORM, EMA $EMA_DECAY, TF32 开启"
echo "CPU:      $(nproc) 核, dataloader workers $WORKERS (nproc-2)"
echo "检查点:   $CKPT_DIR（每 $CHECKPOINT_BATCHES 批次存 interrupt.pt；Ctrl+C 存精确位置）"
echo "日志:     $LOG_FILE（终端同步输出：每 10 batch 一行进度 + 吞吐 + 显存占用）"
if [ -n "$RESUME" ] && [ "$RESUME" = "resume" ]; then
    echo "模式:     断点续训（自动选 $CKPT_DIR 下最新检查点）"
fi

# ---------- 前置检查：GPU 显存 ----------
if command -v nvidia-smi >/dev/null 2>&1; then
    FREE_MB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')"
    echo "GPU 空闲显存: ${FREE_MB} MiB"
    if [ "$FREE_MB" -lt 6000 ]; then
        echo "警告: 空闲显存 < 6GB，llama-server 可能仍在运行。"
        echo "本脚本不会杀任何进程——请先自行关闭占用显存的程序，或用 EPOCHS=0 bash $0 取消。"
        echo "5 秒后仍将继续（显存不足时 PyTorch 会自行报错）..."
        sleep 5
    fi
else
    echo "警告: 未找到 nvidia-smi"
fi

# ---------- 训练 ----------
# resume：interrupt.pt（Ctrl+C 存的）/ epoch_N.pt / best.pt 按 mtime 取最新，
# 不再固定 best.pt——中断续训时 epoch_N.pt 往往比 best.pt 新。
RESUME_ARG=()
if [ "$RESUME" = "resume" ]; then
    LATEST_CKPT="$(ls -t "$CKPT_DIR"/interrupt.pt "$CKPT_DIR"/epoch_*.pt "$CKPT_DIR"/best.pt 2>/dev/null | head -1 || true)"
    if [ -n "$LATEST_CKPT" ]; then
        echo "续训检查点: $LATEST_CKPT"
        RESUME_ARG=(--resume "$LATEST_CKPT")
    else
        echo "未找到可续的检查点（$CKPT_DIR），从头开始训练"
    fi
fi

# 数据参数：0/空 = 不限制（全部）
DATA_ARGS=(--max-files "$MAX_FILES")
if [ "$MAX_NPZ" -gt 0 ]; then
    DATA_ARGS+=(--max-npz "$MAX_NPZ")
fi
if [ "$VAL_MAX_NPZ" -gt 0 ]; then
    DATA_ARGS+=(--val-max-npz "$VAL_MAX_NPZ")
fi

cd "$SCRIPT_DIR"
PYTHON_GIL=0 "$PYTHON" -u train_stargo.py \
    --mini \
    --device cuda \
    --data-dir "$REPO_ROOT/data" \
    "${DATA_ARGS[@]}" \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --auto-batch \
    --vram-target-gb "$VRAM_TARGET_GB" \
    --max-batch "$MAX_BATCH" \
    --lr "$LR" \
    --max-grad-norm "$MAX_GRAD_NORM" \
    --ema-decay "$EMA_DECAY" \
    --warmup-epochs 0 \
    --lr-schedule polynomial \
    --num-workers "$WORKERS" \
    --checkpoint-dir "$CKPT_DIR" \
    --checkpoint-interval 1 \
    --checkpoint-batches "$CHECKPOINT_BATCHES" \
    --log-interval 10 \
    "${RESUME_ARG[@]}" \
    2>&1 | tee "$LOG_FILE"
TRAIN_STATUS=${PIPESTATUS[0]}

if [ "$TRAIN_STATUS" -eq 130 ]; then
    echo ""
    echo "⏹ 训练被中断（Ctrl+C）。"
    if [ -f "$CKPT_DIR/interrupt.pt" ]; then
        echo "  已保存 interrupt.pt（精确批次位置 + 优化器状态，续训自动回放跳过已训批次）。"
    else
        echo "  尚无任何已训练批次，未保存中断检查点。"
    fi
    echo "  日志已落地: $LOG_FILE"
    echo "  续训: bash trainer/train_gpu.sh resume"
    exit 130
fi

if [ "$TRAIN_STATUS" -ne 0 ]; then
    echo ""
    echo "✗ 训练失败（exit $TRAIN_STATUS），日志: $LOG_FILE"
    echo "  可用 'bash trainer/train_gpu.sh resume' 从最新检查点续训"
    exit "$TRAIN_STATUS"
fi

# ---------- 训练后：导出权重 + Rust 侧桥验证 ----------
echo ""
echo "=== 导出已训练头权重 → safetensors ==="
PYTHON_GIL=0 "$PYTHON" -u export_weights.py \
    --variant mini \
    --checkpoint "$CKPT_DIR/best.pt" \
    --out "$CKPT_DIR/stargo_heads.safetensors" \
    2>&1 | tee -a "$LOG_FILE"

echo ""
echo "=== Rust 权重桥验证 ==="
( cd "$REPO_ROOT/engine" && cargo run --quiet -- \
    --verify-weights --weights "$CKPT_DIR/stargo_heads.safetensors" ) 2>&1 | tee -a "$LOG_FILE"

echo ""
echo "✓ 全部完成。产物:"
echo "  检查点:   $CKPT_DIR/ (best.pt + epoch_*.pt)"
echo "  safetensors: $CKPT_DIR/stargo_heads.safetensors"
echo "  日志:     $LOG_FILE"