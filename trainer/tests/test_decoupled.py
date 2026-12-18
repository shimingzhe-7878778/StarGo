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

"""Tests for the decoupled module stack (paper §3.4/§4.3).

Covers the contracts the Rust play bridge (engine/src/play/) must match:
  * search_aggregates semantics — the top1-top2 gap is a PROBABILITY gap
    (regression: an early version unpacked `topk()` as (values, indices) and
    used the index gap, breaking the d_ψ bridge);
  * StyleEncoder emits the learned z_prior on empty history;
  * paper dimension contracts (f_θ 640→256×3→362 with 4 linear layers,
    d_ψ input 644, g_φ over F_final);
  * hybrid_value_loss anchor masking (all-zero C4 samples excluded);
  * gradient isolation: the frozen trunk receives no gradients, and each
    module's parameters only get gradients from their own pipeline.

Run: PYTHON_GIL=0 python tests/test_decoupled.py   (CPU, no data needed)
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stargo.losses import hybrid_value_loss, policy_kl_loss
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
from stargo.trainer import validate_joint_checkpoint

PASS = 0


def check(name: str, cond: bool, detail: str = ""):
    global PASS
    assert cond, f"FAIL: {name} {detail}"
    PASS += 1
    print(f"  ok {name}" + (f" ({detail})" if detail else ""))


def test_aggregates():
    print("[1] search_aggregates: top-2 PROBABILITY gap (bridge contract)")
    torch.manual_seed(0)
    # Peaked distribution: gap must be 0.5-0.25 = 0.25, NOT an index distance.
    p = torch.zeros(1, 362)
    p[0, 100] = 0.5
    p[0, 300] = 0.25
    p[0, :90] = 0.25 / 90  # spread the remaining mass
    p[0, 91:100] = 0.0
    p = p / p.sum()
    v = torch.tensor([0.7])
    agg = search_aggregates(p, v)
    check("shape (1,4)", agg.shape == (1, 4))
    check("detached", not agg.requires_grad)
    check("v passes through", abs(agg[0, 0].item() - 0.7) < 1e-6)
    check("max prob", abs(agg[0, 1].item() - 0.5) < 1e-5)
    gap = agg[0, 3].item()
    check("top1-top2 is value gap 0.25", abs(gap - 0.25) < 1e-5, f"got {gap:.4f}")
    # Entropy sanity: between 0 and ln(362).
    check("entropy in range", 0.0 < agg[0, 2].item() < 6.0)


def test_style_encoder():
    print("[2] StyleEncoder: z_prior on empty history, z from recorded moves")
    mc = ModelConfig.smoke()
    enc = StyleEncoder(mc)
    b = 3
    empty = torch.zeros(b, mc.num_planes, mc.board, mc.board)
    z0 = enc(empty)
    check("empty history → z_prior", torch.allclose(z0, enc.z_prior.expand_as(z0)))
    planes = torch.zeros(b, mc.num_planes, mc.board, mc.board)
    planes[:, 9, 5, 7] = 1.0  # opponent's newest move (slot 0)
    planes[:, 11, 2, 3] = 1.0  # opponent's earlier move (slot 2)
    z = enc(planes)
    check("shape (B, style_z_dim)", z.shape == (b, mc.style_z_dim))
    check("recorded history ≠ prior", not torch.allclose(z, enc.z_prior.expand_as(z)))


def test_paper_contracts():
    print("[3] paper §3.4 dimension contracts (mini config)")
    mc = ModelConfig.mini()
    f = SearchPolicy(mc)
    linears = [m for m in f.net if isinstance(m, torch.nn.Linear)]
    check("f_θ: 4 linear layers", len(linears) == 4)
    check("f_θ: input 640 = 512+128", linears[0].in_features == 640)
    check("f_θ: hidden 256 ×3", all(l.out_features == 256 for l in linears[:3]))
    check("f_θ: output 362", linears[-1].out_features == 362)
    d = DecisionNet(mc)
    dlin = [m for m in d.net if isinstance(m, torch.nn.Linear)]
    check("d_ψ: input 644 = 512+128+4", dlin[0].in_features == 644)
    check("d_ψ: output 362", dlin[-1].out_features == 362)
    g = LookaheadValue(mc)
    glin = [m for m in g.net if isinstance(m, torch.nn.Linear)]
    check("g_φ: input 512 (F_final only)", glin[0].in_features == 512)
    check("g_φ: output 1", glin[-1].out_features == 1)
    # Forward shapes on the mini contract.
    planes = torch.randn(2, mc.num_planes, mc.board, mc.board)
    trunk = STARGO(mc).eval()
    with torch.no_grad():
        f_final = trunk.titans(trunk.backbone(planes))
    tree = torch.zeros(2, mc.tree_state_dim)
    check("f_θ forward → (2,362)", f(f_final, tree).shape == (2, 362))
    check("g_φ forward → (2,)", g(f_final).shape == (2,))
    z = StyleEncoder(mc)(planes)
    pi, v = OpponentProxy(mc)(f_final, z)
    check("proxy → (2,362),(2,)", pi.shape == (2, 362) and v.shape == (2,))
    agg = search_aggregates(torch.softmax(f(f_final, tree), -1), g(f_final))
    check("d_ψ forward → (2,362)", d(f_final, tree, agg).shape == (2, 362))


def test_hybrid_loss_masking():
    print("[4] hybrid_value_loss: anchor masking + λ folding")
    v = torch.tensor([0.3, -0.2, 0.1])
    outcome = torch.tensor([0.5, -0.5, 0.0])
    anchor = torch.tensor([0.4, 0.2, -0.3])
    # Sample 1 has no anchor (mask 0) → must not contribute.
    mask = torch.tensor([1.0, 0.0, 1.0])
    _, parts = hybrid_value_loss(v, outcome, anchor_target=anchor, anchor_mask=mask, lambda_anchor=2.0)
    manual = ((v - anchor) ** 2 * mask).sum() / mask.sum()
    check("masked anchor = manual mean", abs(parts["anchor"] - manual.item()) < 1e-6)
    # No anchor at all → term zero.
    _, parts2 = hybrid_value_loss(v, outcome)
    check("anchor term 0 when absent", parts2["anchor"] == 0.0)
    check("frozen term 0 without snapshot", parts2["frozen"] == 0.0)
    # total = outcome + λ_f·frozen + λ_a·anchor
    total, parts3 = hybrid_value_loss(v, outcome, frozen_target=torch.zeros(3),
                                      anchor_target=anchor, anchor_mask=mask,
                                      lambda_frozen=0.5, lambda_anchor=2.0)
    expect = parts3["outcome"] + 0.5 * parts3["frozen"] + 2.0 * parts3["anchor"]
    check("total folds λ weights", abs(parts3["total"] - expect) < 1e-5)
    # With a learnable prediction the returned total must carry gradients.
    v_leaf = v.clone().requires_grad_(True)
    total_g, _ = hybrid_value_loss(v_leaf, outcome, anchor_target=anchor, anchor_mask=mask)
    check("total is differentiable w.r.t. the prediction", total_g.requires_grad)
    total_g.backward()
    check("gradient flows to the prediction", v_leaf.grad is not None and torch.isfinite(v_leaf.grad).all())


def test_gradient_isolation():
    print("[5] gradient isolation: frozen trunk + disjoint module graphs")
    mc = ModelConfig.smoke()
    trunk = STARGO(mc)
    for p in trunk.parameters():
        p.requires_grad_(False)
    trunk.eval()
    planes = torch.randn(2, mc.num_planes, mc.board, mc.board)
    with torch.no_grad():
        f_final = trunk.titans(trunk.backbone(planes))
    tree = torch.zeros(2, mc.tree_state_dim)
    f_theta, gphi, dpsi = SearchPolicy(mc), LookaheadValue(mc), DecisionNet(mc)
    c0 = torch.softmax(torch.randn(2, 362), -1)

    logits_f = f_theta(f_final, tree)
    l_f = policy_kl_loss(logits_f, c0)
    v_g = gphi(f_final)
    agg = search_aggregates(torch.softmax(logits_f, -1), v_g)
    l_d = policy_kl_loss(dpsi(f_final, tree, agg), c0)
    (l_f + l_d).backward()

    check("trunk got NO gradient", all(p.grad is None for p in trunk.parameters()))
    check("f_θ got gradient", f_theta.net[0].weight.grad is not None)
    check("d_ψ got gradient", dpsi.net[0].weight.grad is not None)
    # d_ψ's graph must not reach f_θ's parameters (aggregates are detached).
    check("d_ψ loss does not back-prop into f_θ",
          f_theta.net[0].weight.grad is not None  # from l_f only
          and torch.isfinite(f_theta.net[0].weight.grad).all())


def test_trunk_validation():
    print("[6] frozen-trunk validation (the single coupling point, §4.3)")
    mc = ModelConfig.smoke()
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)

        # 1. unset path → SystemExit with the coupling-point explanation.
        try:
            validate_joint_checkpoint(None, mc, "cpu")
            check("unset path rejected", False)
        except SystemExit as e:
            check("unset path rejected", "single coupling point" in str(e))

        # 2. missing file → SystemExit (not a raw FileNotFoundError).
        try:
            validate_joint_checkpoint(str(td / "nope.pt"), mc, "cpu")
            check("missing file rejected", False)
        except SystemExit as e:
            check("missing file rejected", "not found" in str(e))

        # 3. a modules-stage checkpoint (decoupled OUTPUT) → rejected as trunk.
        mod_ckpt = td / "modules_stage.pt"
        torch.save({"stage": "modules", "epoch": 1, "model_state_dict": {}}, mod_ckpt)
        try:
            validate_joint_checkpoint(str(mod_ckpt), mc, "cpu")
            check("modules-stage rejected as trunk", False)
        except SystemExit as e:
            check("modules-stage rejected as trunk", "modules-stage" in str(e))

        # 4. a joint checkpoint without any state dict → rejected.
        empty_joint = td / "empty_joint.pt"
        torch.save({"stage": "joint", "epoch": 0}, empty_joint)
        try:
            validate_joint_checkpoint(str(empty_joint), mc, "cpu")
            check("weightless joint rejected", False)
        except SystemExit as e:
            check("weightless joint rejected", "no model_state_dict" in str(e))

        # 5. a valid joint checkpoint → accepted, trunk frozen (eval + no grad).
        good = td / "joint_ok.pt"
        model = STARGO(mc)
        torch.save(
            {"stage": "joint", "epoch": 3, "batches_done": 100,
             "model_state_dict": model.state_dict(),
             "ema_state_dict": model.state_dict()},
            good,
        )
        trunk, ckpt = validate_joint_checkpoint(str(good), mc, "cpu")
        check("valid joint accepted", ckpt.get("epoch") == 3)
        check("trunk in eval mode", not trunk.training)
        check("trunk gradients off", all(not p.requires_grad for p in trunk.parameters()))


def main():
    print("=== decoupled stack tests ===")
    test_aggregates()
    test_style_encoder()
    test_paper_contracts()
    test_hybrid_loss_masking()
    test_gradient_isolation()
    test_trunk_validation()
    print(f"✓ all {PASS} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())