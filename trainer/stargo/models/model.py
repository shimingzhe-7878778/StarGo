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
