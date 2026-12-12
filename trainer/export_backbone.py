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

"""Export the frozen CNN+Swin backbone to safetensors (backbone weight bridge).

The backbone is inference-only in the Rust runtime (paper §3.2: static frozen
hybrid trunk), so every BatchNorm is **folded into its preceding conv** before
export — the folded model *is* the reference model whose outputs are stored as
golden vectors, which makes the Rust replay verification exact by construction:

    cd engine && cargo run -- --verify-backbone --backbone-weights ../checkpoints/stargo_backbone.safetensors

Tensor naming follows the PyTorch `state_dict` names of the folded model
(`cnn.stem.0.*`, `cnn.layer{i}.{j}.conv{1,2}.*`, `swin.blocks.{i}.attn.*`,
`gate.0.*`, ...); folded BN entries disappear (their modules become Identity).
Golden vectors: `golden/backbone_planes_{i}` (flattened 22×19×19 NCHW) and
`golden/backbone_out_{i}` (the backbone's 512-dim output).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))

from export_weights import write_safetensors
from stargo.models import STARGO, ModelConfig

N_GOLDEN = 2


def fold_bn_into_conv(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Identity:
    """Fold eval-mode BatchNorm stats into the conv; return an Identity
    replacement so the folded model's forward *is* the reference."""
    scale = bn.weight / (bn.running_var + bn.eps).sqrt()
    shift = bn.bias - bn.running_mean * scale
    conv.weight.data = conv.weight.data * scale.view(-1, 1, 1, 1)
    conv.bias = nn.Parameter(shift.clone())
    return nn.Identity()


def fold_backbone_bn(model: STARGO) -> None:
    cnn = model.backbone.cnn
    cnn.stem[1] = fold_bn_into_conv(cnn.stem[0], cnn.stem[1])
    for i in range(1, 5):
        stage = getattr(cnn, f"layer{i}")
        for blk in stage:
            blk.bn1 = fold_bn_into_conv(blk.conv1, blk.bn1)
            blk.bn2 = fold_bn_into_conv(blk.conv2, blk.bn2)
            if blk.downsample is not None:
                blk.downsample[1] = fold_bn_into_conv(
                    blk.downsample[0], blk.downsample[1]
                )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent
        / "checkpoints"
        / "stargo_backbone.safetensors",
        help="output safetensors path",
    )
    ap.add_argument(
        "--variant",
        choices=["smoke", "mini", "full"],
        default="mini",
        help="model config whose backbone to export (mini = paper scale)",
    )
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="load trained weights (best.pt) before export; default: random init",
    )
    ap.add_argument("--seed", type=int, default=1234, help="golden-input RNG seed")
    ap.add_argument(
        "--golden",
        type=int,
        default=N_GOLDEN,
        help="number of golden plane vectors to embed",
    )
    args = ap.parse_args()

    cfg = {"smoke": ModelConfig.smoke, "mini": ModelConfig.mini, "full": ModelConfig}[
        args.variant
    ]()
    print(f"building STARGO ({args.variant} config) on CPU ...")
    model = STARGO(cfg)
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"loaded trained weights from {args.checkpoint} (epoch {ckpt.get('epoch')})")
    model.eval()

    # Golden planes: reference outputs from the *unfolded* model, then fold
    # and re-check — BN folding must not change the function (eval-mode BN is
    # affine), so any drift here means the folding math is wrong.
    torch.manual_seed(args.seed)
    planes = torch.randn(args.golden, cfg.num_planes, cfg.board, cfg.board)
    with torch.no_grad():
        ref_unfolded = [model.backbone(planes[i : i + 1])[0].clone() for i in range(args.golden)]

    fold_backbone_bn(model)
    model.eval()
    with torch.no_grad():
        for i in range(args.golden):
            out = model.backbone(planes[i : i + 1])[0]
            drift = (out - ref_unfolded[i]).abs().max().item()
            print(f"  golden[{i}] fold-drift max|Δ|: {drift:.2e}")
            if drift > 1e-4:
                raise SystemExit(f"BN folding changed the function (drift {drift})")

    tensors: dict[str, tuple[list[int], bytes]] = {}
    with torch.no_grad():
        for name, p in model.backbone.named_parameters():
            arr = p.detach().contiguous().float().numpy()
            tensors[name] = (list(arr.shape), arr.tobytes())
        bb = model.backbone
        for i in range(args.golden):
            pin = planes[i].contiguous().float().numpy().reshape(-1)
            pout = bb(planes[i : i + 1])[0].contiguous().float().numpy()
            tensors[f"golden/backbone_planes_{i}"] = (list(pin.shape), pin.tobytes())
            tensors[f"golden/backbone_out_{i}"] = (list(pout.shape), pout.tobytes())
            # per-stage intermediates for bridge debugging
            f_cnn = bb.cnn(planes[i : i + 1])
            swin_pooled = bb.swin(planes[i : i + 1])
            f_swin = bb.swin_proj(swin_pooled)
            g = torch.sigmoid(bb.gate(torch.cat([f_cnn, f_swin], dim=1)))
            for tag, arr in (
                ("f_cnn", f_cnn),
                ("swin_pooled", swin_pooled),
                ("f_swin", f_swin),
                ("gate", g),
            ):
                a = arr.reshape(-1).contiguous().float().numpy()
                tensors[f"golden/dbg_{tag}_{i}"] = (list(a.shape), a.tobytes())
            # CNN per-layer activations (re-run the branch manually)
            x = planes[i : i + 1]
            cnn = bb.cnn
            with torch.no_grad():
                v = torch.relu(cnn.stem(x))
                tensors[f"golden/dbg_cnn_stem_{i}"] = (
                    list(v.reshape(-1).shape), v.reshape(-1).contiguous().float().numpy().tobytes())
                for li in range(1, 5):
                    v = getattr(cnn, f"layer{li}")(v)
                    tensors[f"golden/dbg_cnn_layer{li}_{i}"] = (
                        list(v.reshape(-1).shape), v.reshape(-1).contiguous().float().numpy().tobytes())
                v = cnn.pool(v).reshape(-1)
                tensors[f"golden/dbg_cnn_pool_{i}"] = (list(v.shape), v.contiguous().float().numpy().tobytes())
            # Swin per-block tokens + fine-grained sub-stage snapshots
            # (re-run the encoder manually, mirroring the Rust dbg tags)
            from stargo.models.swin import build_attn_mask, window_partition, window_reverse
            sw = bb.swin
            with torch.no_grad():
                xx = torch.nn.functional.pad(x, (0, sw.pad, 0, sw.pad))
                tok = sw.patch_embed(xx).flatten(2).transpose(1, 2)
                tensors[f"golden/dbg_swin_patch_{i}"] = (
                    list(tok.reshape(-1).shape), tok.reshape(-1).contiguous().float().numpy().tobytes())
                H = W = sw.grid
                # mirror SwinEncoder.forward: the mask persists across blocks
                # (recomputed only on shifted blocks; an unshifted block after
                # a shifted one still receives the previous mask)
                mask = None
                for bi, blk in enumerate(sw.blocks):
                    if blk.shift_size > 0:
                        mask = build_attn_mask(H, W, blk.window_size, blk.shift_size, tok.device)
                    n1 = blk.norm1(tok)
                    tensors[f"golden/dbg_swin_block{bi}_norm1_{i}"] = (
                        list(n1.reshape(-1).shape), n1.reshape(-1).contiguous().float().numpy().tobytes())
                    shortcut = tok
                    xw = n1.view(1, H, W, blk.dim)
                    if blk.shift_size > 0:
                        xw = torch.roll(xw, shifts=(-blk.shift_size, -blk.shift_size), dims=(1, 2))
                    windows = window_partition(xw, blk.window_size).view(-1, blk.window_size ** 2, blk.dim)
                    aw = blk.attn(windows, mask)
                    tensors[f"golden/dbg_swin_block{bi}_attn_{i}"] = (
                        list(aw.reshape(-1).shape), aw.reshape(-1).contiguous().float().numpy().tobytes())
                    aw2 = aw.view(-1, blk.window_size, blk.window_size, blk.dim)
                    shifted_back = window_reverse(aw2, blk.window_size, 1, H, W)
                    if blk.shift_size > 0:
                        xw = torch.roll(shifted_back, shifts=(blk.shift_size, blk.shift_size), dims=(1, 2))
                    else:
                        xw = shifted_back
                    res = shortcut + xw.view(1, H * W, blk.dim)
                    tensors[f"golden/dbg_swin_block{bi}_res_{i}"] = (
                        list(res.reshape(-1).shape), res.reshape(-1).contiguous().float().numpy().tobytes())
                    n2 = blk.norm2(res)
                    tensors[f"golden/dbg_swin_block{bi}_norm2_{i}"] = (
                        list(n2.reshape(-1).shape), n2.reshape(-1).contiguous().float().numpy().tobytes())
                    tok = res + blk.mlp(n2)
                    tensors[f"golden/dbg_swin_block{bi}_mlp_{i}"] = (
                        list(tok.reshape(-1).shape), tok.reshape(-1).contiguous().float().numpy().tobytes())
                    tensors[f"golden/dbg_swin_block{bi}_{i}"] = (
                        list(tok.reshape(-1).shape), tok.reshape(-1).contiguous().float().numpy().tobytes())

    metadata = {
        "format": "pt",
        "model": "stargo-backbone",
        "variant": args.variant,
        "checkpoint": str(args.checkpoint) if args.checkpoint else "",
        "num_planes": str(cfg.num_planes),
        "board": str(cfg.board),
        "feature_dim": str(cfg.feature_dim),
        "alpha": str(cfg.alpha),
        "cnn_base": str(cfg.cnn_base_channels),
        "swin_dim": str(cfg.swin_dim),
        "swin_depth": str(cfg.swin_depth),
        "swin_heads": str(cfg.swin_heads),
        "swin_window": str(cfg.swin_window),
        "swin_patch": str(cfg.swin_patch),
        "seed": str(args.seed),
    }
    write_safetensors(tensors, metadata, args.out)

    total = sum(len(d) for _, d in tensors.values())
    n_params = sum(
        int(torch.tensor(shape).prod().item()) for shape, _ in tensors.values()
    )
    print(f"exported {len(tensors)} tensors ({total / 1e6:.2f} MB, ~{n_params / 1e6:.2f}M params) -> {args.out}")
    print("\nverify with:")
    print(f"  cd engine && cargo run -- --verify-backbone --backbone-weights {args.out}")


if __name__ == "__main__":
    main()