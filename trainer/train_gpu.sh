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

echo "=== STARGO GPU training ==="
echo "model:      mini (paper scale, backbone ~25.4M, total 27.6M)"
if [ "$MAX_FILES" -eq 0 ]; then
    echo "data:       all $ARCHIVE_COUNT archives x all npz each (val = last 10% of archives)"
    echo "            ⚠ full data ≈ ${ARCHIVE_COUNT}×879MB streamed+decompressed from external"
    echo "              storage; one epoch takes days. Ctrl+C anytime saves interrupt.pt;"
    echo "              resume with: bash trainer/train_gpu.sh resume"
else
    echo "data:       first $MAX_FILES archives (of $ARCHIVE_COUNT)"
fi
if [ "$MAX_NPZ" -gt 0 ]; then
    echo "            first $MAX_NPZ npz per archive"
fi
echo "validation: at most $VAL_MAX_NPZ npz per archive (0 = unlimited)"
echo "training:   $EPOCHS epochs, batch auto-calibrated to ${VRAM_TARGET_GB}GB VRAM target, lr $LR (polynomial), grad-clip $MAX_GRAD_NORM, EMA $EMA_DECAY, TF32 on"
echo "cpu:        $(nproc) cores, dataloader workers $WORKERS (nproc-2)"
echo "checkpoints: $CKPT_DIR (interrupt.pt every $CHECKPOINT_BATCHES batches; Ctrl+C saves exact position)"
echo "log:        $LOG_FILE (mirrored to terminal: one progress line per 10 batches + throughput + VRAM)"
if [ -n "$RESUME" ] && [ "$RESUME" = "resume" ]; then
    echo "mode:       resume from the newest checkpoint under $CKPT_DIR"
fi

# ---------- Pre-flight: GPU VRAM ----------
if command -v nvidia-smi >/dev/null 2>&1; then
    FREE_MB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')"
    echo "GPU free VRAM: ${FREE_MB} MiB"
    if [ "$FREE_MB" -lt 6000 ]; then
        echo "WARNING: free VRAM < 6GB — something (e.g. llama-server) may still be running."
        echo "This script never kills processes — close VRAM consumers yourself, or cancel with EPOCHS=0 bash $0."
        echo "Continuing in 5s anyway (PyTorch will error out if VRAM is truly insufficient)..."
        sleep 5
    fi
else
    echo "WARNING: nvidia-smi not found"
fi

# ---------- Training ----------
# resume: pick interrupt.pt (Ctrl+C saves) / epoch_N.pt / best.pt by mtime —
# not fixed to best.pt, because on an interrupted run epoch_N.pt is usually
# newer than best.pt.
RESUME_ARG=()
if [ "$RESUME" = "resume" ]; then
    LATEST_CKPT="$(ls -t "$CKPT_DIR"/interrupt.pt "$CKPT_DIR"/epoch_*.pt "$CKPT_DIR"/best.pt 2>/dev/null | head -1 || true)"
    if [ -n "$LATEST_CKPT" ]; then
        echo "resuming from: $LATEST_CKPT"
        RESUME_ARG=(--resume "$LATEST_CKPT")
    else
        echo "no resumable checkpoint found under $CKPT_DIR — training from scratch"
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
    echo "⏹ Training interrupted (Ctrl+C)."
    if [ -f "$CKPT_DIR/interrupt.pt" ]; then
        echo "  interrupt.pt saved (exact batch position + optimizer state; resume replay-skips consumed batches)."
    else
        echo "  no trained batch yet — no interrupt checkpoint saved."
    fi
    echo "  log: $LOG_FILE"
    echo "  resume: bash trainer/train_gpu.sh resume"
    exit 130
fi

if [ "$TRAIN_STATUS" -ne 0 ]; then
    echo ""
    echo "✗ training failed (exit $TRAIN_STATUS), log: $LOG_FILE"
    echo "  resume from the newest checkpoint with: bash trainer/train_gpu.sh resume"
    exit "$TRAIN_STATUS"
fi

# ---------- Post-training: export weights + Rust bridge verification ----------
echo ""
echo "=== exporting trained head weights → safetensors ==="
PYTHON_GIL=0 "$PYTHON" -u export_weights.py \
    --variant mini \
    --checkpoint "$CKPT_DIR/best.pt" \
    --out "$CKPT_DIR/stargo_heads.safetensors" \
    2>&1 | tee -a "$LOG_FILE"

echo ""
echo "=== Rust weight-bridge verification ==="
( cd "$REPO_ROOT/engine" && cargo run --quiet -- \
    --verify-weights --weights "$CKPT_DIR/stargo_heads.safetensors" ) 2>&1 | tee -a "$LOG_FILE"

echo ""
echo "✓ all done. artifacts:"
echo "  checkpoints:  $CKPT_DIR/ (best.pt + epoch_*.pt)"
echo "  safetensors:  $CKPT_DIR/stargo_heads.safetensors"
echo "  log:          $LOG_FILE"