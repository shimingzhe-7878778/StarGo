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

# STARGO full GPU training launcher (mini = paper-scale ~27.6M model).
#
# Usage:
#   bash trainer/train_gpu.sh            # train from scratch (default: all
#                                        #   archives x all npz = full dataset)
#   bash trainer/train_gpu.sh resume     # resume from the newest checkpoint
#                                        #   (interrupt.pt / epoch_N.pt / best.pt,
#                                        #    picked by mtime)
#
# Ctrl+C: the Python side catches KeyboardInterrupt and saves interrupt.pt at
#   the exact in-epoch batch position (weights + optimizer state + batches_done
#   + best_val), then exits 130; this script recognizes 130 and prints resume
#   guidance instead of a false "training failed".
#   Additionally, periodic in-epoch saves (CHECKPOINT_BATCHES, default every
#   500 batches) make crash/power-loss resumable too — even a one-hour session
#   always leaves a usable checkpoint.
#   On resume, already-consumed batches are replay-skipped (data re-read only,
#   no training compute).
#
# Outputs (paths are conventions of this script — do not change):
#   checkpoints:  checkpoints/gpu_run/best.pt + epoch_N.pt + interrupt.pt
#   log:          logs/train_gpu_<timestamp>.log   (tee'd live, survives reboots)
#   weight export: checkpoints/gpu_run/stargo_heads.safetensors
#   bridge check: Rust --verify-weights runs automatically after success (exit 0 = pass)
#
# Notes:
#   - PYTHON_GIL=0 is mandatory (triton 3.9.0 is not free-threading-safe)
#   - free the GPU VRAM yourself before running (~23 GB occupied = no room)
#   - data streams from external storage (tgz decompression is CPU work);
#     num_workers is set high accordingly

set -euo pipefail

# ---------- Configuration (override via environment) ----------
EPOCHS=${EPOCHS:-10}              # training epochs
MAX_FILES=${MAX_FILES:-0}         # daily archives to use (0 = all — full dataset)
MAX_NPZ=${MAX_NPZ:-0}             # first N npz per archive (0 = all)
VAL_MAX_NPZ=${VAL_MAX_NPZ:-20}    # first N npz per validation archive (0 = all).
                                  # Full-data runs cap validation separately:
                                  # otherwise each epoch's val pass would read
                                  # ~30 GB more from external storage.
BATCH_SIZE=${BATCH_SIZE:-64}      # auto-batch probe starting point only; the
                                  # final value is decided by VRAM calibration
VRAM_TARGET_GB=${VRAM_TARGET_GB:-20}  # VRAM target (fill ~20 GB; actual = min(target, free*0.92))
MAX_BATCH=${MAX_BATCH:-0}         # auto-batch cap (0 = unlimited; e.g. 512 trades
                                  # VRAM for ~3.4x more optimizer steps/epoch)
LR=${LR:-3e-3}                    # peak learning rate (polynomial: eta_0/(1+t))
CHECKPOINT_BATCHES=${CHECKPOINT_BATCHES:-500}  # save interrupt.pt every N in-epoch batches (0 = off)
MAX_GRAD_NORM=${MAX_GRAD_NORM:-1.0}            # global gradient-norm clip (0 = off)
EMA_DECAY=${EMA_DECAY:-0.9999}                 # weight EMA decay (0 = off; validation and best.pt use EMA weights)
# CPU parallelism: total cores - 2 (leave 2 for the main process/system; the
# bottleneck is external-disk decompression)
WORKERS=${WORKERS:-$(( $(nproc) - 2 ))}
RESUME=${1:-}                     # "resume" = continue from latest checkpoint
STARGO_LANG=${STARGO_LANG:-en}    # terminal output language: en (default) or zh (中文)
# mmap prefetch cache (user directive 2026-12-19): stream-load, release after
# use, prefetch upcoming archives via mmap. Default lives on the fast internal
# disk (~/.cache); set CACHE_DIR="" to disable (pure external-disk streaming).
# Blobs are deleted once each archive is consumed (bounded window); set
# CACHE_KEEP=1 to retain them across epochs instead.
CACHE_DIR=${CACHE_DIR:-$HOME/.cache/stargo/npz_blobs}
CACHE_KEEP=${CACHE_KEEP:-0}
PREFETCH_WINDOW=${PREFETCH_WINDOW:-2}
# ----------------------------------------

# say "<english>" "<chinese>" — print a banner/status line in the selected
# language (STARGO_LANG). Numeric training progress comes from the Python side
# (passed --lang "$STARGO_LANG"); this covers the shell's own messages.
say() {
    if [ "$STARGO_LANG" = "zh" ]; then printf '%s\n' "$2"; else printf '%s\n' "$1"; fi
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
PYTHON=/home/shimingzhe/stargo_env315t/bin/python
CKPT_DIR="$REPO_ROOT/checkpoints/gpu_run"
LOG_DIR="$REPO_ROOT/logs"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$LOG_DIR/train_gpu_$STAMP.log"

mkdir -p "$CKPT_DIR" "$LOG_DIR"

ARCHIVE_COUNT=$(ls "$REPO_ROOT/data"/*.tgz 2>/dev/null | wc -l)

say "=== STARGO GPU training ===" "=== STARGO GPU 训练 ==="
say "model:       mini (paper scale, backbone ~25.4M, total 27.6M)" "模型：       mini（论文尺度，主干约 25.4M，总计 27.6M）"
if [ "$MAX_FILES" -eq 0 ]; then
    say "data:        all $ARCHIVE_COUNT archives x all npz each (val = last 10% of archives)" "数据：       全部 $ARCHIVE_COUNT 个归档 × 每个取全部 npz（验证 = 最后 10% 归档）"
    say "             ⚠ full data ≈ ${ARCHIVE_COUNT}×879MB streamed+decompressed from external" "             ⚠ 全量数据 ≈ ${ARCHIVE_COUNT}×879MB，需从外置存储流式读取+解压；"
    say "               storage; one epoch takes days. Ctrl+C anytime saves interrupt.pt;" "               一个 epoch 要数天。随时 Ctrl+C 都会保存 interrupt.pt；"
    say "               resume with: bash trainer/train_gpu.sh resume" "               恢复命令：bash trainer/train_gpu.sh resume"
else
    say "data:        first $MAX_FILES archives (of $ARCHIVE_COUNT)" "数据：       前 $MAX_FILES 个归档（共 $ARCHIVE_COUNT 个）"
fi
if [ "$MAX_NPZ" -gt 0 ]; then
    say "             first $MAX_NPZ npz per archive" "             每个归档取前 $MAX_NPZ 个 npz"
fi
say "validation:  at most $VAL_MAX_NPZ npz per archive (0 = unlimited)" "验证：       每个归档至多 $VAL_MAX_NPZ 个 npz（0 = 不限）"
say "training:    $EPOCHS epochs, batch auto-calibrated to ${VRAM_TARGET_GB}GB VRAM target, lr $LR (polynomial), grad-clip $MAX_GRAD_NORM, EMA $EMA_DECAY, TF32 on" "训练：       $EPOCHS 轮，batch 自动标定至 ${VRAM_TARGET_GB}GB 显存目标，lr $LR（多项式），梯度裁剪 $MAX_GRAD_NORM，EMA $EMA_DECAY，TF32 开"
say "cpu:         $(nproc) cores, dataloader workers $WORKERS (nproc-2)" "cpu：        $(nproc) 核，数据加载 workers $WORKERS（nproc-2）"
say "checkpoints: $CKPT_DIR (interrupt.pt every $CHECKPOINT_BATCHES batches; Ctrl+C saves exact position)" "检查点：     $CKPT_DIR（每 $CHECKPOINT_BATCHES 个 batch 存一次 interrupt.pt；Ctrl+C 保存精确位置）"
say "log:         $LOG_FILE (mirrored to terminal: one progress line per 10 batches + throughput + VRAM)" "日志：       $LOG_FILE（同步到终端：每 10 个 batch 一行进度 + 吞吐量 + 显存）"
if [ -n "$CACHE_DIR" ]; then
    say "data policy: stream + release-after-use + mmap prefetch (cache: $CACHE_DIR, window $PREFETCH_WINDOW$([ "$CACHE_KEEP" = "1" ] && echo ', keep across epochs'))" "数据策略：   流式加载 + 用完释放 + mmap 预读取（缓存：$CACHE_DIR，窗口 $PREFETCH_WINDOW$([ "$CACHE_KEEP" = "1" ] && echo '，跨轮保留')）"
else
    say "data policy: pure streaming from external storage (cache disabled)" "数据策略：   纯流式读取外置存储（缓存已禁用）"
fi
if [ -n "$RESUME" ] && [ "$RESUME" = "resume" ]; then
    say "mode:        resume from the newest checkpoint under $CKPT_DIR" "模式：       从 $CKPT_DIR 下最新的检查点恢复"
fi

# ---------- Pre-flight: GPU VRAM ----------
# Driver-provided NVML API (user directive 2026-12-19): stargo/gpu.py binds
# libnvidia-ml.so.1 via ctypes (zero pip dependencies; nvidia-smi is only a
# last-resort fallback inside gpu.py). Invoked by file path so the stargo
# package __init__ (torch import) is never triggered. The script never kills
# processes — it only informs.
GPU_LINE="$("$PYTHON" "$SCRIPT_DIR/stargo/gpu.py" --report 2>/dev/null || true)"
FREE_MB="$("$PYTHON" "$SCRIPT_DIR/stargo/gpu.py" --free-mb 2>/dev/null || true)"
if [ -n "$FREE_MB" ]; then
    say "GPU: ${GPU_LINE}" "GPU：${GPU_LINE}"
    say "GPU free VRAM: ${FREE_MB} MiB" "GPU 空闲显存：${FREE_MB} MiB"
    if [ "$FREE_MB" -lt 6000 ]; then
        say "WARNING: free VRAM < 6GB — something (e.g. llama-server) may still be running (see the process list above)." "警告：空闲显存 < 6GB——可能仍有程序（如 llama-server）在占用（见上方进程列表）。"
        say "This script never kills processes — close VRAM consumers yourself, or cancel with EPOCHS=0 bash $0." "本脚本绝不会杀进程——请自行关闭显存占用方，或用 EPOCHS=0 bash $0 取消。"
        say "Continuing in 5s anyway (PyTorch will error out if VRAM is truly insufficient)..." "5 秒后继续（若显存确实不足，PyTorch 会报错）..."
        sleep 5
    fi
else
    say "WARNING: no GPU info available — the NVML library and nvidia-smi both failed" "警告：拿不到显卡信息——NVML 库与 nvidia-smi 均不可用"
fi

# ---------- Training ----------
# resume: pick interrupt.pt (Ctrl+C saves) / epoch_N.pt / best.pt by mtime —
# not fixed to best.pt, because on an interrupted run epoch_N.pt is usually
# newer than best.pt.
RESUME_ARG=()
if [ "$RESUME" = "resume" ]; then
    LATEST_CKPT="$(ls -t "$CKPT_DIR"/interrupt.pt "$CKPT_DIR"/epoch_*.pt "$CKPT_DIR"/best.pt 2>/dev/null | head -1 || true)"
    if [ -n "$LATEST_CKPT" ]; then
        say "resuming from: $LATEST_CKPT" "从以下检查点恢复：$LATEST_CKPT"
        RESUME_ARG=(--resume "$LATEST_CKPT")
    else
        say "no resumable checkpoint found under $CKPT_DIR — training from scratch" "在 $CKPT_DIR 下未找到可恢复的检查点——从头开始训练"
    fi
fi

# Data args: 0/empty = unlimited (use everything)
DATA_ARGS=(--max-files "$MAX_FILES")
if [ "$MAX_NPZ" -gt 0 ]; then
    DATA_ARGS+=(--max-npz "$MAX_NPZ")
fi
if [ "$VAL_MAX_NPZ" -gt 0 ]; then
    DATA_ARGS+=(--val-max-npz "$VAL_MAX_NPZ")
fi

CACHE_ARGS=()
if [ -n "$CACHE_DIR" ]; then
    mkdir -p "$CACHE_DIR"
    CACHE_ARGS+=(--cache-dir "$CACHE_DIR" --prefetch-window "$PREFETCH_WINDOW")
    [ "$CACHE_KEEP" = "1" ] && CACHE_ARGS+=(--cache-keep)
fi

cd "$SCRIPT_DIR"
PYTHON_GIL=0 "$PYTHON" -u train_stargo.py \
    --mini \
    --lang "$STARGO_LANG" \
    --device cuda \
    --data-dir "$REPO_ROOT/data" \
    "${CACHE_ARGS[@]}" \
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
    say "⏹ Training interrupted (Ctrl+C)." "⏹ 训练已中断（Ctrl+C）。"
    if [ -f "$CKPT_DIR/interrupt.pt" ]; then
        say "  interrupt.pt saved (exact batch position + optimizer state; resume replay-skips consumed batches)." "  已保存 interrupt.pt（精确 batch 位置 + 优化器状态；恢复时会回放跳过已训练 batch）。"
    else
        say "  no trained batch yet — no interrupt checkpoint saved." "  尚未训练任何 batch——未保存中断检查点。"
    fi
    say "  log: $LOG_FILE" "  日志：$LOG_FILE"
    say "  resume: bash trainer/train_gpu.sh resume" "  恢复：bash trainer/train_gpu.sh resume"
    exit 130
fi

if [ "$TRAIN_STATUS" -ne 0 ]; then
    echo ""
    say "✗ training failed (exit $TRAIN_STATUS), log: $LOG_FILE" "✗ 训练失败（退出码 $TRAIN_STATUS），日志：$LOG_FILE"
    say "  resume from the newest checkpoint with: bash trainer/train_gpu.sh resume" "  用以下命令从最新检查点恢复：bash trainer/train_gpu.sh resume"
    exit "$TRAIN_STATUS"
fi

# ---------- Post-training: export weights + Rust bridge verification ----------
echo ""
say "=== exporting trained head weights → safetensors ===" "=== 导出已训练头权重 → safetensors ==="
PYTHON_GIL=0 "$PYTHON" -u export_weights.py \
    --variant mini \
    --checkpoint "$CKPT_DIR/best.pt" \
    --out "$CKPT_DIR/stargo_heads.safetensors" \
    2>&1 | tee -a "$LOG_FILE"

echo ""
say "=== Rust weight-bridge verification ===" "=== Rust 权重桥验证 ==="
( cd "$REPO_ROOT/engine" && cargo run --quiet -- \
    --verify-weights --weights "$CKPT_DIR/stargo_heads.safetensors" ) 2>&1 | tee -a "$LOG_FILE"

echo ""
say "✓ all done. artifacts:" "✓ 全部完成。产物："
say "  checkpoints:  $CKPT_DIR/ (best.pt + epoch_*.pt)" "  检查点：      $CKPT_DIR/（best.pt + epoch_*.pt）"
say "  safetensors:  $CKPT_DIR/stargo_heads.safetensors" "  safetensors： $CKPT_DIR/stargo_heads.safetensors"
say "  log:          $LOG_FILE" "  日志：        $LOG_FILE"