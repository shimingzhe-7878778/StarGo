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

"""Loss functions for the supervised core (paper §4.2, §4.3).

Joint (warmup) stage — three heads against the self-play targets:
  - policy head : KL(target || predicted) over the 362 move distribution
  - value head  : MSE(scalar value, target value)
  - score head  : cross-entropy over the 842 score-class distribution

Decoupled stage (paper §4.3 Pipelines 2-4, each module trained by its own
pipeline with isolated gradients):
  - f_theta : KL against the normalised C0 visit distribution (Pipeline 2)
  - g_phi   : reality-grounded HYBRID supervision (Pipeline 3 / §3.4.2):
              L = L_outcome + lambda_frozen * L_frozen + lambda_anchor * L_anchor
  - d_psi   : KL against the C0 visit distribution on the aggregated decision
              input (Pipeline 4; decision-flip labels need live MCTS and are
              deferred)
  - opponent proxy : KL against the C1 (next-turn) visit distribution
              (§3.4.1 pre-training; frozen before lookahead integration)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def policy_kl_loss(
    policy_logits: torch.Tensor, policy_target: torch.Tensor
) -> torch.Tensor:
    """KL(target || predicted) over the move distribution.

    Args:
        policy_logits: (B, 362) raw logits from the policy head.
        policy_target: (B, 362) target distribution (normalised visit counts).

    Returns:
        Scalar KL loss (mean over batch).
    """
    log_probs = F.log_softmax(policy_logits, dim=-1)
    # KL(target || predicted) = sum target * (log target - log predicted)
    # Only the -target * log predicted term depends on the model; the
    # target * log target term is constant and dropped (it doesn't affect
    # gradients and simplifies the loss reporting).
    kl = -(policy_target * log_probs).sum(dim=-1).mean()
    return kl


def value_mse_loss(
    value_pred: torch.Tensor, value_target: torch.Tensor
) -> torch.Tensor:
    """MSE(scalar value, target value).

    Args:
        value_pred: (B,) predicted scalar value in [-1, 1].
        value_target: (B,) target scalar value in [-1, 1].

    Returns:
        Scalar MSE loss (mean over batch).
    """
    return F.mse_loss(value_pred, value_target)


def score_ce_loss(
    score_logits: torch.Tensor, score_target: torch.Tensor
) -> torch.Tensor:
    """Cross-entropy over the 842 score-class distribution.

    Args:
        score_logits: (B, 842) raw logits from the score head.
        score_target: (B, 842) target distribution (normalised score counts).

    Returns:
        Scalar cross-entropy loss (mean over batch).
    """
    # score_target is a distribution, not a class index; use soft cross-entropy.
    log_probs = F.log_softmax(score_logits, dim=-1)
    ce = -(score_target * log_probs).sum(dim=-1).mean()
    return ce


def hybrid_value_loss(
    value_pred: torch.Tensor,
    outcome_target: torch.Tensor,
    frozen_target: torch.Tensor | None = None,
    anchor_target: torch.Tensor | None = None,
    anchor_mask: torch.Tensor | None = None,
    lambda_frozen: float = 0.5,
    lambda_anchor: float = 2.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """g_phi hybrid supervision (paper §3.4.2 / Pipeline 3).

    L_total = L_outcome + lambda_frozen * L_frozen + lambda_anchor * L_anchor

    * L_outcome: MSE against the reality-grounded TD target (win-loss from
      the side-to-move's perspective, backed by the actual game result) —
      the PRIMARY label; the frozen evaluator is an auxiliary, never a cap.
    * L_frozen: MSE against the frozen evaluator snapshot v_frozen. Skipped
      when no snapshot exists yet — the paper updates snapshots
      capability-based after each training round (lambda_frozen < 1 by spec).
    * L_anchor: MSE against the Rule-Engine-style anchor on the positions
      where one is available. The npz source is `valueTargetsNCHW` C4 (the
      final area/territory margin — the closest match to the paper's "final
      precise score" anchor); samples with an all-zero C4 (weight 0 in the
      source data) are masked out via ``anchor_mask``. lambda_anchor sits in
      the paper's soft-label range 2.0-3.0 (the hard 5.0 is reserved for
      ladder/life-and-death anchors, which the npz data cannot express).
    """
    l_out = F.mse_loss(value_pred, outcome_target)
    total = l_out
    parts = {"outcome": l_out.item()}
    if frozen_target is not None:
        l_fr = F.mse_loss(value_pred, frozen_target)
        total = total + lambda_frozen * l_fr
        parts["frozen"] = l_fr.item()
    else:
        parts["frozen"] = 0.0
    if anchor_target is not None:
        if anchor_mask is not None:
            m = anchor_mask.to(value_pred.dtype)
            diff2 = (value_pred - anchor_target) ** 2
            l_anch = (diff2 * m).sum() / m.sum().clamp(min=1.0)
        else:
            l_anch = F.mse_loss(value_pred, anchor_target)
        total = total + lambda_anchor * l_anch
        parts["anchor"] = l_anch.item()
    else:
        parts["anchor"] = 0.0
    parts["total"] = total.item()
    return total, parts


def total_loss(
    policy_logits: torch.Tensor,
    value_pred: torch.Tensor,
    score_logits: torch.Tensor,
    policy_target: torch.Tensor,
    value_target: torch.Tensor,
    score_target: torch.Tensor,
    w_policy: float = 1.0,
    w_value: float = 1.0,
    w_score: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute the weighted total loss and return per-head breakdown.

    Returns:
        (total_loss, {"policy": ..., "value": ..., "score": ..., "total": ...})
    """
    l_pol = policy_kl_loss(policy_logits, policy_target)
    l_val = value_mse_loss(value_pred, value_target)
    l_scr = score_ce_loss(score_logits, score_target)
    total = w_policy * l_pol + w_value * l_val + w_score * l_scr
    breakdown = {
        "policy": l_pol.item(),
        "value": l_val.item(),
        "score": l_scr.item(),
        "total": total.item(),
    }
    return total, breakdown
