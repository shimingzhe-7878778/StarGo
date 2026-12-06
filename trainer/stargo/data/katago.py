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

"""KataGo ``npzs`` decoding helpers.

The STARGO self-play data is KataGo-compatible with custom extensions. The key
field is ``binaryInputNCHWPacked``: ``num_planes`` binary board planes, each
packed little-endian into ``ceil(board^2 / 8)`` bytes (46 bytes for 19x19,
361 bits + 7 padding). This mirrors KataGo's ``unpackBinaryBoardFromBytes``.

Third-party attribution (MIT):
    The ``npzs`` data format and the decoding approach implemented here
    reference KataGo — Copyright 2025 David J Wu ("lightvector") and/or other
    authors of the content in that repository, MIT licensed,
    https://github.com/lightvector/KataGo (see its LICENSE). STARGO's code is
    an original implementation written against the public format; KataGo's
    copyright and permission notice are preserved here per the MIT terms.
    KataGo is also cited as reference [12] in 论文.txt.
"""

from __future__ import annotations

import numpy as np

BOARD = 19
POINTS = BOARD * BOARD
MOVES = POINTS + 1  # 362 = 361 points + pass


def unpack_binary_planes(packed: np.ndarray, board: int = BOARD) -> np.ndarray:
    """Unpack KataGo binary input planes.

    Args:
        packed: uint8 array of shape ``(num_planes, bytes_per_plane)`` or
            ``(N, num_planes, bytes_per_plane)``.
        board: board side length (19).

    Returns:
        float32 array of shape ``(..., num_planes, board, board)`` with values in
        {0, 1}. The leading dimensions of ``packed`` are preserved.
    """
    packed = np.ascontiguousarray(packed)
    bytes_per_plane = packed.shape[-1]
    num_planes = packed.shape[-2]
    lead = packed.shape[:-2]

    bits = np.unpackbits(packed, axis=-1, bitorder="little")  # (..., num_planes, 8*bpp)
    bits = bits[..., : board * board]
    planes = bits.reshape(lead + (num_planes, board, board))
    return planes.astype(np.float32)


def normalize_policy(policy_counts: np.ndarray) -> np.ndarray:
    """Convert raw visit counts (int16) into a probability distribution.

    Args:
        policy_counts: shape ``(2, 362)``, ``(N, 2, 362)``, or ``(362,)``.

    Returns:
        float32 distribution of shape ``(..., 362)`` summing to 1. The two rows
        (if present) are averaged before normalisation (the two rows encode the
        two players' visit counts; the training target is the aggregate).
        Negative or zero counts are clipped; if the total is zero a uniform
        distribution is returned.
    """
    counts = policy_counts.astype(np.float32)
    counts = np.clip(counts, 0.0, None)
    # If the last dim is 2 (before 362), average over it to get (..., 362).
    if counts.ndim >= 2 and counts.shape[-2] == 2:
        counts = counts.mean(axis=-2)
    # Now counts is (..., 362); normalise the last axis.
    if counts.ndim >= 1 and counts.shape[-1] == MOVES:
        total = counts.sum(axis=-1, keepdims=True)
        nonzero = total > 0
        dist = np.divide(
            counts, total, out=np.zeros_like(counts), where=nonzero
        )
        if not bool(np.all(nonzero)):
            uniform = np.full_like(dist, 1.0 / MOVES)
            dist = np.where(nonzero, dist, uniform)
        return dist
    raise ValueError(f"expected last dim {MOVES}, got {policy_counts.shape}")


def value_target_scalar(value_targets: np.ndarray) -> float:
    """Reduce the custom spatial value target ``(5, 19, 19)`` int8 to a scalar.

    The 5 channels encode spatial value estimates in roughly [-120, 120]; we use
    their mean as the position value, scaled to [-1, 1] for the value head.
    """
    v = value_targets.astype(np.float32)
    mean = v.mean()
    return float(np.clip(mean / 120.0, -1.0, 1.0))


def score_distribution(score_distr: np.ndarray) -> np.ndarray:
    """Normalise the int8 score-classification distribution (sums to 100)."""
    s = score_distr.astype(np.float32)
    total = s.sum()
    if total <= 0:
        return np.full_like(s, 1.0 / s.size)
    return s / total
