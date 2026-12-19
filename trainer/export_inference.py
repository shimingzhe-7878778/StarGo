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

"""Export the DECOUPLED inference stack to one safetensors file (play bridge v2).

Paper §3.4/§4.3 module decomposition (replaces the v1 monolithic
policy/value/score-head export):

    planes (22 x 361)
      -> FrozenBackbone (CNN+Swin, BN folded at export) -> F_bb
      -> TitansMemory (residual GELU MLP)               -> F_final (512)
      -> f_theta  SearchPolicy   [F_final ⊕ tree(128)]  -> 362 priority logits
      -> g_phi    LookaheadValue [F_final]              -> value scalar
      -> d_psi    DecisionNet    [F_final ⊕ tree ⊕ agg] -> 362 final-action logits
      -> style_encoder / opponent_proxy (pre-trained, frozen; exported for the
         runtime look-ahead integration — not consumed by the direct-play path)

The tree-state vector is zero-filled here and in the Rust direct-play path
(the npz data carries no MCTS tree state; §3.4 documents the placeholder).

Two entry points:

  1. CLI (manual):

       python export_inference.py --joint <joint.pt> --modules <modules.pt>

  2. Programmatic (automatic — user directive 2026-12-19 "做自动导出"):
     `stargo.trainer.train_decoupled` calls `export_decoupled()` after every
     best_modules.pt update, so the play-ready file is refreshed by the
     training run itself and no manual export step is needed.

Inputs:
  --joint     the Pipeline-1 warmup checkpoint (backbone+Titans weights;
              EMA preferred when present)
  --modules   the decoupled-stage checkpoint (f_theta / style_encoder /
              opponent_proxy / g_phi / d_psi states)

Golden vectors: two (planes, globals) pairs — random, and random planes with
the realistic Chinese-rules globals encoding — plus the Python reference
outputs (f_final, f_theta logits, g_phi value, d_psi logits, style z, proxy
outputs). The Rust side replays them end-to-end:

    cd engine && cargo run -- --verify-inference \
        --inference-weights ../checkpoints/gpu_run/stargo_inference.safetensors
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from export_backbone import fold_backbone_bn
from export_weights import write_safetensors
from stargo.models import (
    STARGO,
    ModelConfig,
    DecisionNet,
    LookaheadValue,
    OpponentProxy,
    SearchPolicy,
    StyleEncoder,
    search_aggregates,
)

MODULE_PREFIXES = {
    "f_theta": SearchPolicy,
    "style_encoder": StyleEncoder,
    "opponent_proxy": OpponentProxy,
    "g_phi": LookaheadValue,
    "d_psi": DecisionNet,
}


def realistic_globals(komi: float = 7.5, white_to_move: bool = False) -> list[float]:
    """The 19 KataGo-V7 global features for a standard Chinese-rules position.

    Mirrors ``go::globals::board_to_globals_v7`` in the Rust engine (kept for
    golden-vector fidelity and the future look-ahead integration; the
    decoupled module I/O does not consume globals — the paper's module specs
    have no global-features channel).
    """
    g = [0.0] * 19
    self_komi = komi if white_to_move else -komi
    g[5] = self_komi / 20.0
    g[6] = 1.0
    g[7] = 0.5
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


def export_decoupled(
    joint_path,
    modules_path,
    out_path=None,
    model_cfg: "ModelConfig | None" = None,
    seed: int = 1234,
    use_ema: bool = True,
    variant_label: str | None = None,
) -> Path:
    """Build the decoupled-v2 inference file from a joint + modules checkpoint.

    Returns the output path. Raises on any failure (missing checkpoint,
    schema mismatch, BN-fold drift) — callers that treat the export as a
    best-effort refresh (the trainer's auto-export) wrap this in try/except.
    """
    cfg = model_cfg if model_cfg is not None else ModelConfig.mini()
    variant = variant_label or "auto"
    joint_path = Path(joint_path)
    modules_path = Path(modules_path)
    out = Path(out_path) if out_path else modules_path.parent / "stargo_inference.safetensors"
    print(f"building STARGO ({variant} config) on CPU ...")

    # ---- frozen trunk from the joint checkpoint ----
    model = STARGO(cfg)
    jckpt = torch.load(joint_path, map_location="cpu", weights_only=False)
    if use_ema and jckpt.get("ema_state_dict") is not None:
        model.load_state_dict(jckpt["ema_state_dict"])
        print(f"[trunk] loaded EMA weights from {joint_path} (epoch {jckpt.get('epoch')})")
    else:
        model.load_state_dict(jckpt["model_state_dict"])
        print(f"[trunk] loaded raw weights from {joint_path} (epoch {jckpt.get('epoch')})")
    model.eval()

    # ---- decoupled modules ----
    mckpt = torch.load(modules_path, map_location="cpu", weights_only=False)
    if mckpt.get("stage") != "modules":
        raise SystemExit(f"{modules_path}: not a modules-stage checkpoint (stage={mckpt.get('stage')!r})")
    mods = {name: cls(cfg) for name, cls in MODULE_PREFIXES.items()}
    for name, m in mods.items():
        m.load_state_dict(mckpt[name])
        m.eval()
    print(f"[modules] loaded from {modules_path} (epoch {mckpt.get('epoch')})")

    # ---- golden inputs ----
    torch.manual_seed(seed)
    n_golden = 2
    planes = torch.randn(n_golden, cfg.num_planes, cfg.board, cfg.board)
    globals_t = torch.zeros(n_golden, cfg.global_dim)
    globals_t[0] = torch.rand(cfg.global_dim) * 2.0 - 1.0
    globals_t[1] = torch.tensor(realistic_globals(), dtype=torch.float32)
    tree = torch.zeros(n_golden, cfg.tree_state_dim)

    # ---- BN fold + function-preservation check (relative tolerance, same
    # criterion as the Rust bridge: |Δ| ≤ 1e-4·(1+|ref|)) ----
    def reference():
        with torch.no_grad():
            f_bbs = [model.backbone(planes[i : i + 1]) for i in range(n_golden)]
            f_finals = [model.titans(f) for f in f_bbs]
            outs = []
            for i in range(n_golden):
                logits_f = mods["f_theta"](f_finals[i], tree[i : i + 1])
                v_g = mods["g_phi"](f_finals[i])
                agg = search_aggregates(torch.softmax(logits_f, dim=-1), v_g)
                logits_d = mods["d_psi"](f_finals[i], tree[i : i + 1], agg)
                z = mods["style_encoder"](planes[i : i + 1])
                pi_p, v_p = mods["opponent_proxy"](f_finals[i], z)
                outs.append((logits_f, v_g, logits_d, z, pi_p, v_p))
        return f_finals, outs

    ref_unfolded, _ = reference()
    fold_backbone_bn(model)
    model.eval()
    ref_folded, out_folded = reference()
    for i in range(n_golden):
        worst = 0.0
        for a, b in zip(ref_folded[i], ref_unfolded[i]):
            worst = max(worst, ((a - b).abs() / (1.0 + b.abs())).max().item())
        if worst > 1e-4:
            raise SystemExit(f"BN folding changed the function (golden[{i}] rel drift {worst:.3e} > 1e-4)")
        print(f"  golden[{i}] fold-drift: rel max {worst:.2e} ≤ 1e-4 ✓")

    # ---- collect tensors ----
    tensors: dict[str, tuple[list[int], bytes]] = {}

    def put(name: str, arr: torch.Tensor) -> None:
        a = arr.detach().contiguous().float().numpy()
        tensors[name] = (list(a.shape), a.tobytes())

    for prefix, module in (
        ("", model.backbone),
        ("titans.", model.titans),
        *( (f"{name}.", m) for name, m in mods.items() ),
    ):
        for pname, p in module.named_parameters():
            put(f"{prefix}{pname}", p)

    for i in range(n_golden):
        logits_f, v_g, logits_d, z, pi_p, v_p = out_folded[i]
        put(f"golden/planes_{i}", planes[i].reshape(-1))
        put(f"golden/globals_{i}", globals_t[i])
        put(f"golden/tree_{i}", tree[i])
        put(f"golden/f_final_{i}", ref_folded[i][0])
        put(f"golden/f_theta_logits_{i}", logits_f[0])
        put(f"golden/g_phi_value_{i}", v_g[0].reshape(()))
        put(f"golden/d_psi_logits_{i}", logits_d[0])
        put(f"golden/style_z_{i}", z[0])
        put(f"golden/proxy_pi_{i}", pi_p[0])
        put(f"golden/proxy_v_{i}", v_p[0].reshape(()))

    metadata = {
        "format": "pt",
        "model": "stargo-inference",
        "schema": "decoupled-v2",
        "variant": variant,
        "joint_checkpoint": str(joint_path),
        "joint_epoch": str(jckpt.get("epoch", "")),
        "joint_weights": "ema" if (use_ema and jckpt.get("ema_state_dict") is not None) else "raw",
        "modules_checkpoint": str(modules_path),
        "modules_epoch": str(mckpt.get("epoch", "")),
        "num_planes": str(cfg.num_planes),
        "board": str(cfg.board),
        "feature_dim": str(cfg.feature_dim),
        "tree_state_dim": str(cfg.tree_state_dim),
        "f_theta_input_dim": str(cfg.feature_dim + cfg.tree_state_dim),
        "f_theta_hidden": str(cfg.f_theta_hidden),
        "g_phi_hidden": str(cfg.g_phi_hidden),
        "d_psi_hidden": str(cfg.d_psi_hidden),
        "d_psi_input_dim": str(cfg.feature_dim + cfg.tree_state_dim + cfg.d_psi_agg_dim),
        "style_hidden": str(cfg.style_hidden),
        "style_heads": str(cfg.style_heads),
        "style_layers": str(cfg.style_layers),
        "style_z_dim": str(cfg.style_z_dim),
        "proxy_width": str(cfg.proxy_width),
        "proxy_layers": str(cfg.proxy_layers),
        "global_dim": str(cfg.global_dim),
        "cnn_base": str(cfg.cnn_base_channels),
        "swin_dim": str(cfg.swin_dim),
        "swin_depth": str(cfg.swin_depth),
        "swin_heads": str(cfg.swin_heads),
        "swin_window": str(cfg.swin_window),
        "swin_patch": str(cfg.swin_patch),
        # Ruleset the Rust globals module encodes (for golden fidelity).
        "rules_ko": "positional",
        "rules_scoring": "area",
        "rules_tax": "none",
        "rules_suicide_legal": "0",
        "seed": str(seed),
    }
    write_safetensors(tensors, metadata, out)

    total = sum(len(d) for _, d in tensors.values())
    print(f"exported {len(tensors)} tensors ({total / 1e6:.2f} MB) -> {out}")
    for name in ("f_theta", "g_phi", "d_psi"):
        m = mods[name]
        print(f"  {name}: {sum(p.numel() for p in m.parameters()):,} params")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--joint", type=Path, required=True,
                    help="Pipeline-1 warmup checkpoint (backbone+Titans; EMA preferred)")
    ap.add_argument("--modules", type=Path, required=True,
                    help="decoupled-stage checkpoint (the five module state dicts)")
    ap.add_argument("--out", type=Path, default=None,
                    help="output safetensors path (default: <modules dir>/stargo_inference.safetensors)")
    ap.add_argument("--variant", choices=["smoke", "mini", "full"], default="mini",
                    help="model config the checkpoints were trained with")
    ap.add_argument("--seed", type=int, default=1234, help="golden-input RNG seed")
    ap.add_argument("--no-ema", action="store_true", help="force raw joint weights")
    args = ap.parse_args()

    cfg = {"smoke": ModelConfig.smoke, "mini": ModelConfig.mini, "full": ModelConfig}[args.variant]()
    out = export_decoupled(
        args.joint, args.modules, args.out, cfg, args.seed, not args.no_ema, args.variant
    )
    print("\nverify with:")
    print(f"  cd engine && cargo run -- --verify-inference --inference-weights {out}")


if __name__ == "__main__":
    main()