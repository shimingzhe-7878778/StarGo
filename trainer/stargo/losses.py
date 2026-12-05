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

Three heads, each with a real loss computed against the self-play targets:
  - f_theta policy head : KL(target || predicted) over the 362 move distribution
  - g_phi   value head  : MSE(scalar value, target value)
  - score head          : cross-entropy over the 842 score-class distribution

The total loss is the weighted sum; weights default to 1.0 but are exposed for
tuning.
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
