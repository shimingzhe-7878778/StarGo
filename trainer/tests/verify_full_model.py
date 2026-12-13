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

"""Verify the full STARGO model forward pass and parameter counts."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from stargo.models import STARGO, ModelConfig


def main():
    print("=== full model verification ===\n")

    cfg = ModelConfig()
    model = STARGO(cfg)

    # parameter counts
    params = model.param_summary()
    print("parameter counts:")
    for k, v in params.items():
        print(f"  {k}: {v:,}")

    # forward verification
    print("\nforward verification:")
    batch_size = 2
    planes = torch.randn(batch_size, cfg.num_planes, cfg.board, cfg.board)
    global_feats = torch.randn(batch_size, cfg.global_dim)

    model.eval()
    with torch.no_grad():
        out = model(planes, global_feats)

    print(f"  input: {planes.shape}")
    print(f"  policy_logits: {out['policy_logits'].shape}")
    print(f"  value: {out['value'].shape}")
    print(f"  score_logits: {out['score_logits'].shape}")

    # check output ranges
    print(f"\noutput range check:")
    print(f"  policy_logits: [{out['policy_logits'].min():.3f}, {out['policy_logits'].max():.3f}]")
    print(f"  value: [{out['value'].min():.3f}, {out['value'].max():.3f}]")
    print(f"  score_logits: [{out['score_logits'].min():.3f}, {out['score_logits'].max():.3f}]")

    print("\n[OK] full model verification passed")


if __name__ == "__main__":
    main()
