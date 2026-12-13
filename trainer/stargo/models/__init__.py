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

"""Neural modules of the STARGO supervised training core.

Joint (Pipeline-1 warmup) stack: ``STARGO`` = HybridBackbone + TitansMemory +
policy/value/score heads, trained as one model.

Decoupled stack (paper §3.4 / §4.3, stage ``modules``): the independently
trained EI pipelines — ``SearchPolicy`` (f_θ), ``StyleEncoder`` +
``OpponentProxy`` (style-aware look-ahead pre-training), ``LookaheadValue``
(g_φ, hybrid supervision) and ``DecisionNet`` (d_ψ) — each consuming the
frozen trunk feature with isolated gradients.
"""

from .model import (
    DecisionNet,
    HybridBackbone,
    LookaheadValue,
    ModelConfig,
    OpponentProxy,
    STARGO,
    SearchPolicy,
    StyleEncoder,
    TitansMemory,
    search_aggregates,
)
from .swin import SwinEncoder

__all__ = [
    "HybridBackbone",
    "STARGO",
    "ModelConfig",
    "TitansMemory",
    "SwinEncoder",
    "SearchPolicy",
    "StyleEncoder",
    "OpponentProxy",
    "LookaheadValue",
    "DecisionNet",
    "search_aggregates",
]
