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

"""The STARGO supervised-core model.

Architecture (paper §3.2):
  input planes (22 x 19 x 19)
    -> ResNet18-style CNN branch      -> f_cnn   (512)
    -> 4-layer / 8-head Swin encoder  -> f_swin  (512)
    -> gated hybrid:  alpha*f_cnn + (1-alpha)*f_swin  -> F_bb (512)
  F_bb (static backbone; frozen after the convergence phase)
    -> Titans 3-layer MLP (hidden 512, ~800K params) -> F_Titans (512)
    -> F_final = alpha*frozen(F_bb) + (1-alpha)*(F_adapt o F_Titans)
  F_final (+ global features)
    -> f_theta policy head  -> 362 move logits
    -> g_phi   value head   -> scalar position value
    -> score head           -> 842 score-class logits

``ModelConfig`` defaults target the ~25.1M backbone parameter count reported in
the training logs; use ``ModelConfig.smoke()`` for tiny CPU verification runs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .swin import SwinEncoder


@dataclass
class ModelConfig:
    num_planes: int = 22
    board: int = 19
    global_dim: int = 19
    feature_dim: int = 512
    num_moves: int = 362
    score_dim: int = 842

    # hybrid fusion gate (paper / training logs: alpha = 0.3)
    alpha: float = 0.3

    # CNN branch
    cnn_base_channels: int = 224

    # Swin branch
    swin_dim: int = 448
    swin_depth: int = 4
    swin_heads: int = 8
    swin_window: int = 5
    swin_patch: int = 2
    swin_mlp_ratio: float = 4.0

    # Titans memory MLP (paper: 3 layers, hidden 512, ~800K params)
    titans_hidden: int = 512

    # ---- decoupled module dims (paper §3.4 / §3.4.1 / §4.3) ----
    # f_theta: 4-layer MLP hidden 256, input F_final(512) + tree state(128)
    f_theta_hidden: int = 256
    tree_state_dim: int = 128
    # g_phi value head (hidden 256; the paper gives no head dims beyond f_theta's)
    g_phi_hidden: int = 256
    # style encoder: 2-layer Transformer encoder stack, hidden 128, 4 heads (§3.4.1)
    style_hidden: int = 128
    style_heads: int = 4
    style_layers: int = 2
    style_z_dim: int = 64  # z_opponent output dim (§3.4.1: 64-dim)
    # opponent proxy: 6-layer residual net, FiLM-conditioned (§3.4.1)
    proxy_width: int = 128
    proxy_layers: int = 6
    # d_psi: decision net over F_final + tree state + search aggregates (§3.4)
    d_psi_hidden: int = 256
    d_psi_agg_dim: int = 4  # [v_gphi, p_max, entropy, top2_gap] (detached)

    dropout: float = 0.1

    @classmethod
    def smoke(cls) -> "ModelConfig":
        """Tiny CPU-friendly variant for pipeline verification (loss must decrease)."""
        return cls(
            feature_dim=64,
            cnn_base_channels=16,
            swin_dim=32,
            swin_depth=2,
            swin_heads=2,
            swin_window=5,
            titans_hidden=64,
        )

    @classmethod
    def mini(cls) -> "ModelConfig":
        """Paper-scale backbone (~25M params): the minimal *real* training config.

        Paper §3.2: ResNet18 CNN + 4-layer 8-head Swin, feature_dim 512,
        Titans hidden 512 (~800K). The training logs report a frozen backbone
        of 25,106,944 params; measured for this config: backbone 25.40M,
        total 27.63M. Unlike ``smoke()`` (a pipeline stub), every dimension
        here follows the paper, so trained heads are weight-bridge compatible
        with the Rust runtime (trunk 531 -> 512 -> 362/1/842).
        """
        return cls(cnn_base_channels=88, swin_dim=256)


class ResNet18Branch(nn.Module):
    """ResNet18-style feature branch (4 residual stages, no classification head).

    22 x 19 x 19 -> stride-2 stem -> 10 x 10 -> stages at 10 x 10 / 5 x 5 / 3 x 3,
    globally pooled to a feature vector.
    """

    def __init__(self, in_channels: int, base: int, out_dim: int):
        super().__init__()
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 8
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
        )
        self.layer1 = self._stage(c1, c1, 2)
        self.layer2 = self._stage(c1, c2, 2, stride=2)
        self.layer3 = self._stage(c2, c3, 2, stride=2)
        self.layer4 = self._stage(c3, c4, 2, stride=2)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c4, out_dim),
        )

    @staticmethod
    def _stage(cin: int, cout: int, blocks: int, stride: int = 1) -> nn.Sequential:
        layers = [BasicBlock(cin, cout, stride)]
        layers += [BasicBlock(cout, cout) for _ in range(blocks - 1)]
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x)
        return self.head(x)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True)
        if stride != 1 or cin != cout:
            self.downsample = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride=stride, bias=False),
                nn.BatchNorm2d(cout),
            )
        else:
            self.downsample = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class TitansMemory(nn.Module):
    """3-layer MLP long-term memory (paper §3.2): input 512 -> hidden 512 -> 512,
    ~800K parameters. Trained alongside the supervised core; in the full system
    it updates online with surprise-driven momentum (deferred)."""

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)  # residual memory correction


class HybridBackbone(nn.Module):
    """CNN + Swin dual-branch hybrid with the paper's gated fusion."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cnn = ResNet18Branch(cfg.num_planes, cfg.cnn_base_channels, cfg.feature_dim)
        self.swin = SwinEncoder(
            in_channels=cfg.num_planes,
            board=cfg.board,
            dim=cfg.swin_dim,
            depth=cfg.swin_depth,
            num_heads=cfg.swin_heads,
            window_size=cfg.swin_window,
            patch_size=cfg.swin_patch,
            mlp_ratio=cfg.swin_mlp_ratio,
        )
        self.swin_proj = nn.Linear(cfg.swin_dim, cfg.feature_dim)
        # Gating: input-dependent blend of the two branches (static default = alpha).
        self.gate = nn.Sequential(
            nn.Linear(cfg.feature_dim * 2, cfg.feature_dim),
            nn.Sigmoid(),
        )
        self.alpha = cfg.alpha

    def forward(self, planes: torch.Tensor) -> torch.Tensor:
        f_cnn = self.cnn(planes)
        f_swin = self.swin_proj(self.swin(planes))
        g = self.gate(torch.cat([f_cnn, f_swin], dim=1))
        return self.alpha * g * f_cnn + (1.0 - self.alpha) * (1.0 - g) * f_swin

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class STARGO(nn.Module):
    """Full supervised-core model with policy / value / score heads."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.backbone = HybridBackbone(cfg)
        self.titans = TitansMemory(cfg.feature_dim, cfg.titans_hidden)
        trunk_in = cfg.feature_dim + cfg.global_dim
        self.policy_head = nn.Sequential(
            nn.Linear(trunk_in, cfg.feature_dim),
            nn.ReLU(inplace=True),
            nn.Linear(cfg.feature_dim, cfg.num_moves),
        )
        self.value_head = nn.Sequential(
            nn.Linear(trunk_in, cfg.feature_dim),
            nn.ReLU(inplace=True),
            nn.Linear(cfg.feature_dim, 1),
        )
        self.score_head = nn.Sequential(
            nn.Linear(trunk_in, cfg.feature_dim),
            nn.ReLU(inplace=True),
            nn.Linear(cfg.feature_dim, cfg.score_dim),
        )

    def trunk(self, planes: torch.Tensor, global_feats: torch.Tensor) -> torch.Tensor:
        f_bb = self.backbone(planes)
        f_final = self.titans(f_bb)
        return torch.cat([f_final, global_feats], dim=1)

    def forward(
        self, planes: torch.Tensor, global_feats: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        t = self.trunk(planes, global_feats)
        return {
            "policy_logits": self.policy_head(t),
            "value": self.value_head(t).squeeze(-1),
            "score_logits": self.score_head(t),
        }

    def param_summary(self) -> dict[str, int]:
        def count(mod: nn.Module) -> int:
            return sum(p.numel() for p in mod.parameters())

        return {
            "backbone": count(self.backbone),
            "titans": count(self.titans),
            "policy_head": count(self.policy_head),
            "value_head": count(self.value_head),
            "score_head": count(self.score_head),
            "total": count(self),
        }


# ---------------------------------------------------------------------------
# Decoupled modules (paper §3.4 / §3.4.1 / §4.3, Pipelines 2-4 + 3a/3b).
#
# Each module below is an independently-trained EI pipeline: it consumes the
# FROZEN trunk feature F_final (detached — gradient-level isolation, §4.1),
# has its own optimizer, and its gradients never flow into another module.
# Dimensions mirror the Rust runtime contracts in `engine/src/modules/`
# (f_theta: 4 linear layers hidden 256, input 640 = F_final(512) + tree(128),
# output 362; g_phi value head over F_final; d_psi over F_final + tree +
# aggregates).
# ---------------------------------------------------------------------------


class SearchPolicy(nn.Module):
    """f_θ — the learned replacement for the UCT formula (paper §3.4, Pipeline 2).

    4-layer MLP (hidden 256): input ``F_final (512) ⊕ search-tree state
    (128) = 640``; output = search-priority logits over the 362-move space
    (softmaxed by the loss / caller). Trained by EI on the normalised MCTS
    visit-frequency distribution (KL loss) — from npz data that is
    ``policyTargetsNCMove`` C0.

    The 128-dim tree-state vector (node N, mean Q, parent N, depth, child-Q
    variance — §3.4) is not recoverable from the npz samples, so the training
    path zero-fills it (the Rust runtime fills it from the live MCTS tree once
    search integration lands; zero-fill keeps train/inference consistent
    until then).
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        in_dim = cfg.feature_dim + cfg.tree_state_dim
        h = cfg.f_theta_hidden
        self.net = nn.Sequential(
            nn.Linear(in_dim, h),
            nn.ReLU(inplace=True),
            nn.Linear(h, h),
            nn.ReLU(inplace=True),
            nn.Linear(h, h),
            nn.ReLU(inplace=True),
            nn.Linear(h, cfg.num_moves),
        )

    def forward(self, f_final: torch.Tensor, tree_state: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([f_final, tree_state], dim=1))


class StyleEncoder(nn.Module):
    """Style encoder (paper §3.4.1): opponent's recent moves → z_opponent (64-dim).

    Two-layer Transformer encoder stack (hidden 128, 4 heads). The input
    sequence is the V7 last-five-move history (planes 9-13, newest first):
    slots 0/2/4 are the OPPONENT's moves (play alternates; the planes are
    turn-relative), slots 1/3 our own. Each slot becomes a token: point
    embedding + slot-position embedding + side embedding; empty slots (pass /
    too-short history) are attention-masked. z = mean over the unmasked
    opponent tokens, projected to 64 dims.

    Paper deviation (documented): §3.4.1 asks for the opponent's last N=20-30
    moves; the npz/V7 input only carries the last five, so the encoder sees
    up to 3 opponent moves here. Before the opponent has played any recorded
    move the learned ``z_prior`` default is emitted (the paper's <10-move
    prior, adapted to the data's history depth). Runtime lookahead integration
    (which has the full game history) may feed longer sequences later.
    """

    #: V7 planes carrying the last-five-move history, newest first.
    HISTORY_PLANES = (9, 10, 11, 12, 13)

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.style_hidden
        self.point_emb = nn.Embedding(cfg.board * cfg.board + 1, d)  # +1: "no move"
        self.slot_emb = nn.Embedding(len(self.HISTORY_PLANES), d)
        self.side_emb = nn.Embedding(2, d)  # 0 = opponent, 1 = own
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=cfg.style_heads, dim_feedforward=4 * d,
            dropout=cfg.dropout, batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.style_layers)
        self.z_proj = nn.Linear(d, cfg.style_z_dim)
        self.z_prior = nn.Parameter(torch.zeros(cfg.style_z_dim))
        nn.init.normal_(self.z_prior, std=0.02)

    def forward(self, planes: torch.Tensor) -> torch.Tensor:
        """planes: (B, 22, 19, 19) → z_opponent: (B, 64)."""
        b = planes.shape[0]
        board = planes.shape[-1]
        d = self.point_emb.embedding_dim
        # Per-slot point index: argmax of the (flattened) history plane; a
        # pass or an unrecorded slot is all-zero → "no move" token + masked.
        pts = torch.empty(b, len(self.HISTORY_PLANES), dtype=torch.long, device=planes.device)
        hist = planes[:, list(self.HISTORY_PLANES), :, :].reshape(b, len(self.HISTORY_PLANES), board * board)
        slot_sum = hist.sum(dim=-1)  # (B, S)
        pts = hist.argmax(dim=-1)
        none_id = board * board
        pts = torch.where(slot_sum > 0.5, pts, torch.full_like(pts, none_id))

        slots = torch.arange(len(self.HISTORY_PLANES), device=planes.device)
        # Opponent slots are 0 and 2 (newest-first alternation: slot 0 =
        # opponent's last move, slot 1 = ours, slot 2 = opponent's earlier...).
        side = torch.where(slots % 2 == 0, 0, 1)
        x = self.point_emb(pts) + self.slot_emb(slots)[None] + self.side_emb(side)[None]
        key_padding = slot_sum <= 0.5  # (B, S) True = masked
        enc = self.encoder(x, src_key_padding_mask=key_padding)

        opp_mask = (~key_padding) & (side[None, :] == 0)  # (B, S) unmasked opponent slots
        has_opp = opp_mask.any(dim=1)  # (B,)
        opp = enc * opp_mask.unsqueeze(-1).to(enc.dtype)
        z = opp.sum(dim=1) / opp_mask.sum(dim=1, keepdim=True).clamp(min=1).to(enc.dtype)
        z = self.z_proj(z)
        # Samples with no recorded opponent move emit the learned prior (§3.4.1).
        z = torch.where(has_opp.unsqueeze(-1), z, self.z_prior.expand_as(z))
        return z


class _ResidualMLPBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(width, width),
            nn.ReLU(inplace=True),
            nn.Linear(width, width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.net(x) + x)


class OpponentProxy(nn.Module):
    """Opponent proxy base network (paper §3.4.1, Pipeline 3 pre-training).

    Six-layer residual MLP (width 128) over ``F_final ⊕ z_opponent``; style
    conditions are injected per block via FiLM (scale/shift generated from z).
    Outputs the opponent move distribution π_proxy (362) and an estimated
    value v_proxy. Trained on the C1 (next-turn) visit distribution from the
    npz data, then FROZEN before lookahead integration (§4.1/§4.3: the proxy
    is pre-trained to convergence and frozen; it never receives gradients
    from the other pipelines).

    Paper deviation (documented): §3.4.1 says "64 filters per layer, ~300K
    params" (ResNet-style language); this operates on feature vectors, not
    images, and width 128 lands closest to the ~300K estimate.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        w = cfg.proxy_width
        self.in_proj = nn.Linear(cfg.feature_dim + cfg.style_z_dim, w)
        self.blocks = nn.ModuleList([_ResidualMLPBlock(w) for _ in range(cfg.proxy_layers)])
        # FiLM: z → per-block (gamma, beta), applied as h * (1+gamma) + beta.
        self.film = nn.Linear(cfg.style_z_dim, cfg.proxy_layers * 2 * w)
        self.pi_head = nn.Linear(w, cfg.num_moves)
        self.v_head = nn.Linear(w, 1)

    def forward(self, f_final: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(torch.cat([f_final, z], dim=1))
        w = self.in_proj.out_features
        film = self.film(z).view(z.shape[0], -1, 2, w)  # (B, L, 2, W)
        gamma, beta = film.unbind(dim=2)  # each (B, L, W)
        for i, block in enumerate(self.blocks):
            h = block(h)
            h = h * (1.0 + gamma[:, i]) + beta[:, i]
        return self.pi_head(h), self.v_head(h).squeeze(-1)


class LookaheadValue(nn.Module):
    """g_φ value head — the static evaluator of the look-ahead network (paper §3.4/§3.4.2).

    MLP over F_final (512 → 256 → 256 → 1). Trained with the reality-grounded
    HYBRID supervision (Pipeline 3): outcome (TD-backed win-loss) primary,
    frozen-evaluator snapshot stabilizer (λ_frozen < 1, active once a
    snapshot exists), Rule-Engine-style anchor (λ_anchor in the soft range).
    The style-aware look-ahead simulation around it (StyleEncoder +
    OpponentProxy + Rule-Engine rollouts) is the runtime side; this head is
    its stationary value estimate.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        h = cfg.g_phi_hidden
        self.net = nn.Sequential(
            nn.Linear(cfg.feature_dim, h),
            nn.ReLU(inplace=True),
            nn.Linear(h, h),
            nn.ReLU(inplace=True),
            nn.Linear(h, 1),
        )

    def forward(self, f_final: torch.Tensor) -> torch.Tensor:
        return self.net(f_final).squeeze(-1)


class DecisionNet(nn.Module):
    """d_ψ — the decision network (paper §3.4 decision step, Pipeline 4).

    Aggregates the global search information into the FINAL action
    distribution: input ``F_final (512) ⊕ tree state (128) ⊕ aggregates (4)``
    where the aggregates are detached summaries of the other pipelines'
    outputs — [v_gphi, max π_θ, entropy π_θ, top1-top2 gap]. EI-trained on
    the C0 visit distribution (the paper's decision-flip labels need live MCTS
    and are deferred with the tree-state input).
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        in_dim = cfg.feature_dim + cfg.tree_state_dim + cfg.d_psi_agg_dim
        h = cfg.d_psi_hidden
        self.net = nn.Sequential(
            nn.Linear(in_dim, h),
            nn.ReLU(inplace=True),
            nn.Linear(h, h),
            nn.ReLU(inplace=True),
            nn.Linear(h, cfg.num_moves),
        )

    def forward(self, f_final: torch.Tensor, tree_state: torch.Tensor, aggregates: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([f_final, tree_state, aggregates], dim=1))


def search_aggregates(
    f_theta_probs: torch.Tensor, g_phi_value: torch.Tensor
) -> torch.Tensor:
    """Detached d_ψ aggregate features from the f_θ / g_φ outputs.

    [v_gphi, max π_θ, H(π_θ), top1-top2 gap] — all stop-gradient (the d_ψ
    pipeline must not back-prop into f_θ / g_φ; §4.1 gradient isolation).
    """
    with torch.no_grad():
        p = f_theta_probs.detach()
        top2_vals = p.topk(2, dim=-1).values  # NB: .values — topk also returns indices
        entropy = -(p * (p + 1e-12).log()).sum(dim=-1)
        return torch.stack(
            [
                g_phi_value.detach(),
                top2_vals[:, 0],
                entropy,
                top2_vals[:, 0] - top2_vals[:, 1],
            ],
            dim=1,
        )
