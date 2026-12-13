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

"""Export STARGO head weights + a golden test vector to safetensors (weight bridge v0).

Writes the three supervised heads (policy / value / score — each a
`Sequential(Linear, ReLU, Linear)`, structurally identical to the Rust `Mlp`)
plus a deterministic golden trunk input and the Python reference outputs, into
a single safetensors file that the Rust engine loads and replays:

    cd engine && cargo run -- --verify-weights --weights ../checkpoints/stargo_heads.safetensors

The safetensors writer is hand-rolled (struct + json) so no extra dependency
is needed; the layout is the canonical one (u64 LE header length, space-padded
JSON header, little-endian tensor bytes).

Note: this script exports the three supervised heads only. The CNN+Swin
backbone bridge (BN-folded weights + golden plane vectors) lives in
``export_backbone.py``.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from stargo.models import STARGO, ModelConfig

HEADS = ["policy_head", "value_head", "score_head"]
GOLDEN = {
    "policy_head": "golden/policy_logits",
    "value_head": "golden/value",
    "score_head": "golden/score_logits",
}


def write_safetensors(
    tensors: dict[str, tuple[list[int], bytes]],
    metadata: dict[str, str],
    path: Path,
) -> None:
    """Encode {name: (shape, f32-le-bytes)} into the safetensors binary layout."""
    header: dict = {}
    offset = 0
    blobs: list[bytes] = []
    for name, (shape, data) in tensors.items():
        header[name] = {
            "dtype": "F32",
            "shape": shape,
            "data_offsets": [offset, offset + len(data)],
        }
        offset += len(data)
        blobs.append(data)
    header["__metadata__"] = metadata
    hjson = json.dumps(header).encode("utf-8")
    hjson += b" " * ((8 - len(hjson) % 8) % 8)  # pad to an 8-byte boundary

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hjson)))
        f.write(hjson)
        for b in blobs:
            f.write(b)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "checkpoints" / "stargo_heads.safetensors",
        help="output safetensors path (default: ../checkpoints/stargo_heads.safetensors)",
    )
    ap.add_argument(
        "--variant",
        choices=["smoke", "mini", "full"],
        default="full",
        help="model config whose heads to export (smoke=871K stub, "
        "mini=paper-scale ~25M backbone, full=150.5M)",
    )
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="deprecated alias for --variant smoke",
    )
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="load trained weights (e.g. a best.pt from train_stargo.py) before export; "
        "default: fresh random init (mechanism test only)",
    )
    ap.add_argument("--seed", type=int, default=1234, help="golden-input RNG seed")
    args = ap.parse_args()

    variant = "smoke" if args.smoke else args.variant
    cfg = {
        "smoke": ModelConfig.smoke,
        "mini": ModelConfig.mini,
        "full": ModelConfig,
    }[variant]()
    print(f"building STARGO ({variant} config) on CPU ...")
    model = STARGO(cfg)
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        # Prefer EMA weights (KataGo-style: the moving average is the
        # evaluation/export artifact); fall back to raw for old checkpoints.
        if ckpt.get("ema_state_dict"):
            model.load_state_dict(ckpt["ema_state_dict"])
            print(
                f"loaded EMA weights from {args.checkpoint} (epoch {ckpt.get('epoch')})"
            )
        else:
            model.load_state_dict(ckpt["model_state_dict"])
            print(
                f"loaded trained weights from {args.checkpoint} "
                f"(epoch {ckpt.get('epoch')}, no EMA state — raw weights)"
            )
    model.eval()

    trunk_dim = cfg.feature_dim + cfg.global_dim
    torch.manual_seed(args.seed)
    x = torch.randn(1, trunk_dim)

    tensors: dict[str, tuple[list[int], bytes]] = {}
    with torch.no_grad():
        outputs = {
            "policy_head": model.policy_head(x),
            "value_head": model.value_head(x).squeeze(-1),
            "score_head": model.score_head(x),
        }
        for name in HEADS:
            module = getattr(model, name)
            for pname, p in module.named_parameters():
                arr = p.detach().contiguous().float().numpy()
                tensors[f"{name}.{pname}"] = (list(arr.shape), arr.tobytes())
            out = outputs[name].contiguous().float().numpy()
            tensors[GOLDEN[name]] = (list(out.shape), out.tobytes())

    tensors["golden/trunk_input"] = ([trunk_dim], x.contiguous().float().numpy().tobytes())

    metadata = {
        "format": "pt",
        "model": "stargo-heads",
        "variant": variant,
        "checkpoint": str(args.checkpoint) if args.checkpoint else "",
        "feature_dim": str(cfg.feature_dim),
        "global_dim": str(cfg.global_dim),
        "trunk_dim": str(trunk_dim),
        "seed": str(args.seed),
    }
    write_safetensors(tensors, metadata, args.out)

    total = sum(len(d) for _, d in tensors.values())
    print(f"exported {len(tensors)} tensors ({total / 1e6:.2f} MB) -> {args.out}")
    for name in HEADS:
        w0 = tensors[f"{name}.0.weight"][0]
        w2 = tensors[f"{name}.2.weight"][0]
        print(f"  {name}: [{w0[0]}, {w0[1]}] -> [{w2[0]}, {w2[1]}]")
    print(f"  golden/trunk_input: [{trunk_dim}]")
    print("\nverify with:")
    print(f"  cd engine && cargo run -- --verify-weights --weights {args.out}")


if __name__ == "__main__":
    main()