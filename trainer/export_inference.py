#!/usr/bin/env python3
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

"""Export the complete inference model to one safetensors file (play bridge).

The Rust runtime's GTP play engine needs the *whole* supervised core in one
artifact — the exported heads alone are not enough, because on the training
side the heads consume ``trunk = Titans(backbone(planes)) ⊕ globals`` (531-dim,
see ``stargo/models/model.py``). This script therefore merges:

  * the CNN+Swin backbone with **BatchNorm folded into the preceding convs**
    (same export-time folding as ``export_backbone.py``; the model is frozen
    and always in eval mode, so the folded model *is* the reference model),
  * the Titans memory MLP (raw weights; GELU activations applied in Rust),
  * the three heads (policy 531→512→362 / value →1 / score →842),
  * golden vectors: ``(planes, globals)`` inputs plus the Python reference
    policy/value/score outputs (and the f_final/trunk intermediates for
    per-stage bridge debugging),

so the Rust side can verify end-to-end wiring with:

    cd engine && cargo run -- --verify-inference \
        --inference-weights ../checkpoints/gpu_run/stargo_inference.safetensors

Checkpoint weights: **EMA preferred** (KataGo-style — the moving average is
the play/export artifact); falls back to raw ``model_state_dict`` for old
checkpoints without ``ema_state_dict``.

Globals semantics note: the 19-dim global vector follows KataGo V7
(``cpp/neuralnet/nninputs.cpp::fillRowV7``). The golden "realistic" globals
vector below is built by the same formulas the Rust ``go::globals`` module
implements (komi 7.5, black to move, no history, positional superko, area
scoring, tax none), so a PASS on both goldens checks the head/trunk numerics
while the Rust unit tests check the globals construction itself.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from export_backbone import fold_backbone_bn
from export_weights import write_safetensors
from stargo.models import STARGO, ModelConfig


def realistic_globals(komi: float = 7.5, white_to_move: bool = False) -> list[float]:
    """The 19 KataGo-V7 global features for a standard Chinese-rules position.

    Mirrors ``go::globals::board_to_globals_v7`` in the Rust engine:
      0-4  pass flags of the last five moves (none here)
      5    selfKomi/20 (±komi from the side-to-move's perspective)
      6,7  ko rule: positional superko → (1.0, 0.5)
      8    multi-stone suicide legal → 0 (illegal, Chinese rules)
      9    territory scoring → 0 (area scoring)
      10,11 tax rule → (0, 0) (none)
      12,13 encore phase → 0
      14   pass would end the phase → 0 (no consecutive pass yet)
      15,16 playout doubling advantage → 0
      17   button → 0
      18   komi-parity triangle wave (19×19: odd board area)
    """
    g = [0.0] * 19
    self_komi = komi if white_to_move else -komi
    g[5] = self_komi / 20.0
    g[6] = 1.0
    g[7] = 0.5
    # Parity wave: floor komi to the nearest drawable komi below, triangular
    # modulation with period 2 (see nninputs.cpp fillRowV7 tail).
    board_area = 19 * 19
    drawable_even = board_area % 2 == 0
    if drawable_even:
        komi_floor = (self_komi // 2.0) * 2.0
    else:
        komi_floor = ((self_komi - 1.0) // 2.0) * 2.0 + 1.0
    delta = min(2.0, max(0.0, self_komi - komi_floor))
    if delta < 0.5:
        wave = delta
    elif delta < 1.5:
        wave = 1.0 - delta
    else:
        wave = delta - 2.0
    g[18] = wave
    return g


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="training checkpoint (interrupt.pt / best.pt / epoch_N.pt); "
        "EMA weights are preferred when present",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output safetensors path (default: <checkpoint dir>/stargo_inference.safetensors)",
    )
    ap.add_argument(
        "--variant",
        choices=["smoke", "mini", "full"],
        default="mini",
        help="model config the checkpoint was trained with (mini = paper scale)",
    )
    ap.add_argument("--seed", type=int, default=1234, help="golden-input RNG seed")
    ap.add_argument(
        "--no-ema",
        action="store_true",
        help="force raw weights even when the checkpoint carries ema_state_dict",
    )
    args = ap.parse_args()

    out = args.out or args.checkpoint.parent / "stargo_inference.safetensors"

    cfg = {"smoke": ModelConfig.smoke, "mini": ModelConfig.mini, "full": ModelConfig}[
        args.variant
    ]()
    print(f"building STARGO ({args.variant} config) on CPU ...")
    model = STARGO(cfg)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    use_ema = ckpt.get("ema_state_dict") is not None and not args.no_ema
    if use_ema:
        model.load_state_dict(ckpt["ema_state_dict"])
        print(f"loaded EMA weights from {args.checkpoint} (epoch {ckpt.get('epoch')})")
    else:
        model.load_state_dict(ckpt["model_state_dict"])
        note = "" if ckpt.get("ema_state_dict") is None else " (--no-ema forced)"
        print(
            f"loaded raw weights from {args.checkpoint} "
            f"(epoch {ckpt.get('epoch')}{note})"
        )
    model.eval()

    # ---- golden inputs ----
    # golden[0]: random planes + random globals (pure numerics check).
    # golden[1]: random planes + the realistic Chinese-rules globals vector.
    torch.manual_seed(args.seed)
    n_golden = 2
    planes = torch.randn(n_golden, cfg.num_planes, cfg.board, cfg.board)
    globals_t = torch.zeros(n_golden, cfg.global_dim)
    globals_t[0] = torch.rand(cfg.global_dim) * 2.0 - 1.0
    globals_t[1] = torch.tensor(realistic_globals(), dtype=torch.float32)

    def reference():
        with torch.no_grad():
            out = model(planes, globals_t)
            f_bbs = [model.backbone(planes[i : i + 1])[0] for i in range(n_golden)]
            f_finals = [model.titans(f) for f in f_bbs]
        return out, f_finals

    ref_unfolded, f_final_unfolded = reference()

    # ---- fold BN, re-check the folding is function-preserving ----
    # Tolerance: the same relative criterion the Rust bridge verifies with
    # (|Δ| ≤ 1e-4·(1+|ref|) per element). An absolute bound would false-fail
    # on large-magnitude logits where float32 folding rounding is expected.
    fold_backbone_bn(model)
    model.eval()
    ref_folded, f_final_folded = reference()

    def fold_ok(got: torch.Tensor, want: torch.Tensor) -> float:
        rel = ((got - want).abs() / (1.0 + want.abs())).max().item()
        if rel > 1e-4:
            raise SystemExit(f"BN folding changed the function (rel drift {rel:.3e} > 1e-4)")
        return rel

    for i in range(n_golden):
        worst = 0.0
        for key in ("policy_logits", "value", "score_logits"):
            worst = max(worst, fold_ok(ref_folded[key][i], ref_unfolded[key][i]))
        worst = max(worst, fold_ok(f_final_folded[i], f_final_unfolded[i]))
        print(f"  golden[{i}] fold-drift: rel max {worst:.2e} ≤ 1e-4 ✓")

    # ---- collect tensors ----
    tensors: dict[str, tuple[list[int], bytes]] = {}

    def put(name: str, arr: torch.Tensor) -> None:
        a = arr.detach().contiguous().float().numpy()
        tensors[name] = (list(a.shape), a.tobytes())

    for prefix, module in (
        ("", model.backbone),
        ("titans.", model.titans),
        ("policy_head.", model.policy_head),
        ("value_head.", model.value_head),
        ("score_head.", model.score_head),
    ):
        for pname, p in module.named_parameters():
            put(f"{prefix}{pname}", p)

    trunk_dim = cfg.feature_dim + cfg.global_dim
    for i in range(n_golden):
        put(f"golden/planes_{i}", planes[i].reshape(-1))
        put(f"golden/globals_{i}", globals_t[i])
        put(f"golden/trunk_{i}", torch.cat([f_final_folded[i], globals_t[i]]))
        put(f"golden/f_final_{i}", f_final_folded[i])
        put(f"golden/policy_logits_{i}", ref_folded["policy_logits"][i])
        put(f"golden/value_{i}", ref_folded["value"][i].reshape(()))
        put(f"golden/score_logits_{i}", ref_folded["score_logits"][i])

    metadata = {
        "format": "pt",
        "model": "stargo-inference",
        "variant": args.variant,
        "checkpoint": str(args.checkpoint),
        "epoch": str(ckpt.get("epoch", "")),
        "batches_done": str(ckpt.get("batches_done", "")),
        "weights": "ema" if use_ema else "raw",
        "num_planes": str(cfg.num_planes),
        "board": str(cfg.board),
        "feature_dim": str(cfg.feature_dim),
        "global_dim": str(cfg.global_dim),
        "trunk_dim": str(trunk_dim),
        "alpha": str(cfg.alpha),
        "cnn_base": str(cfg.cnn_base_channels),
        "swin_dim": str(cfg.swin_dim),
        "swin_depth": str(cfg.swin_depth),
        "swin_heads": str(cfg.swin_heads),
        "swin_window": str(cfg.swin_window),
        "swin_patch": str(cfg.swin_patch),
        # Ruleset the Rust globals module encodes by default (Chinese rules:
        # positional superko, suicide illegal, area scoring, tax none).
        "rules_ko": "positional",
        "rules_scoring": "area",
        "rules_tax": "none",
        "rules_suicide_legal": "0",
        "seed": str(args.seed),
    }
    write_safetensors(tensors, metadata, out)

    total = sum(len(d) for _, d in tensors.values())
    print(f"exported {len(tensors)} tensors ({total / 1e6:.2f} MB) -> {out}")
    print("\nverify with:")
    print(f"  cd engine && cargo run -- --verify-inference --inference-weights {out}")


if __name__ == "__main__":
    main()