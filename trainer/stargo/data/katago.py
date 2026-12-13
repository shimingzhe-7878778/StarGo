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

The STARGO self-play data uses the KataGo ``npzs`` training format; the
authoritative field/channel documentation is KataGo's
``cpp/dataio/trainingwrite.h``. The key input field is
``binaryInputNCHWPacked``: ``num_planes`` binary board planes, each packed
into ``ceil(board^2 / 8)`` bytes (46 bytes for 19x19, 361 bits + 7 zero
padding). Within each byte the bits are packed **big-endian style** (point i
goes to bit ``7 - i % 8``), matching KataGo's ``packBits``
(``cpp/dataio/trainingwrite.cpp``) and numpy's *default* ``unpackbits`` bit
order — exactly what KataGo's official Python loader does
(``np.unpackbits(packed, axis=2)`` in
``python/katago/train/data_processing_pytorch.py``).

Third-party attribution (MIT):
    The ``npzs`` data format and the decoding approach implemented here
    follow KataGo — Copyright 2025 David J Wu ("lightvector") and/or other
    authors of the content in that repository, MIT licensed,
    https://github.com/lightvector/KataGo (see its LICENSE). STARGO's code
    is an original implementation written against the public format spec;
    KataGo's copyright and permission notice are preserved here per the MIT
    terms. KataGo is also cited as reference [12] in PAPER.md.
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

    # KataGo packs bits big-endian within each byte (packBits: point i ->
    # bit 7 - i%8), which is numpy's DEFAULT unpackbits bitorder ("big").
    bits = np.unpackbits(packed, axis=-1)  # (..., num_planes, 8*bpp)
    bits = bits[..., : board * board]
    planes = bits.reshape(lead + (num_planes, board, board))
    return planes.astype(np.float32)


def normalize_policy(policy_counts: np.ndarray, channel: int = 0) -> np.ndarray:
    """Convert raw visit counts (int16) into a probability distribution.

    KataGo semantics (``cpp/dataio/trainingwrite.h``, ``policyTargetsNCMove``):
    the two channels are *not* the two players — **C0 is the policy target for
    the current turn, C1 for the next turn** (written from
    ``policyTargetsByTurn[turn]`` / ``[turn+1]`` in ``trainingwrite.cpp``).
    Rows whose target was null/zero-weighted are stored as a uniform dummy of
    1s, not zeros.

    Args:
        policy_counts: shape ``(2, 362)``, ``(N, 2, 362)``, or ``(362,)``.
        channel: which channel to use (0 = this turn — the policy head's EI
            target; 1 = next turn).

    Returns:
        float32 distribution of shape ``(..., 362)`` summing to 1.
        Negative counts are clipped; if the total is zero a uniform
        distribution is returned.
    """
    counts = policy_counts.astype(np.float32)
    counts = np.clip(counts, 0.0, None)
    # Select the requested channel when both are present: (..., 2, 362) -> (..., 362).
    if counts.ndim >= 2 and counts.shape[-2] == 2:
        counts = counts[..., channel, :]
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


def win_loss_value(global_targets: np.ndarray) -> float:
    """Scalar value target in [-1, 1] from a ``globalTargetsNC`` row.

    KataGo semantics (``cpp/dataio/trainingwrite.h``, ``globalTargetsNC``
    C0-3): categorical game result **from the perspective of the player to
    move** — C0 win, C1 loss, C2 no-result (draws are blended into win/loss
    via ``drawEquivalentWinsForWhite``). ``win - loss`` is the value-head
    target. (The user's data is format v2: 64 channels; current KataGo v3 has
    80 and its loader zero-pads — C0/C1 are unchanged across versions.)
    """
    g = np.asarray(global_targets, dtype=np.float32).ravel()
    if g.size < 2:
        raise ValueError(f"globalTargetsNC row needs >= 2 channels, got {g.size}")
    return float(np.clip(g[0] - g[1], -1.0, 1.0))


def value_target_scalar(value_targets: np.ndarray) -> float:
    """Fallback scalar value target from ``valueTargetsNCHW`` channel C4.

    KataGo semantics (``cpp/dataio/trainingwrite.h``, ``valueTargetsNCHW``):
    C0 final ownership [-1,1], C1 ownership-minus-naive-area difference,
    C2-3 future board positions, **C4 final area/territory [-120, 120]** —
    all from the perspective of the player to move (all-zero when the
    corresponding weight C27/C34 is 0). The board mean of C4 scaled by 120
    gives a [-1, 1] scalar.

    (The previous implementation averaged all five channels, mixing ownership
    [-1,1] with area [-120,120] — semantically wrong per the format spec.)
    """
    v = np.asarray(value_targets, dtype=np.float32)
    if v.ndim == 3 and v.shape[0] >= 5:
        c4 = v[4]
    else:  # graceful degradation for unexpected shapes
        c4 = v
    return float(np.clip(c4.mean() / 120.0, -1.0, 1.0))


def territory_anchor(value_targets: np.ndarray) -> tuple[float, float]:
    """(anchor_value, mask) from ``valueTargetsNCHW`` channel C4.

    C4 is the final area/territory margin in [-120, 120] from the
    side-to-move's perspective — the npz data's closest match to the paper's
    Rule-Engine "final precise score" anchor (g_phi hybrid supervision,
    §3.4.2). Scaled by 60 (a decisive ~30-point margin maps to 0.5) and
    clipped to [-1, 1]. Returns mask=0 when C4 is all-zero (the source data
    writes zeros when the corresponding target weight is 0), so the sample
    is excluded from the anchor term rather than contributing a fake 0.
    """
    v = np.asarray(value_targets, dtype=np.float32)
    c4 = v[4] if v.ndim == 3 and v.shape[0] >= 5 else v
    if float(np.abs(c4).sum()) <= 0.0:
        return 0.0, 0.0
    return float(np.clip(c4.mean() / 60.0, -1.0, 1.0)), 1.0


def score_distribution(score_distr: np.ndarray) -> np.ndarray:
    """Normalise KataGo's ``scoreDistrN`` row into a probability distribution.

    KataGo semantics (``cpp/dataio/trainingwrite.h``, ``scoreDistrN``): 842
    int8 score buckets = 2*19*19 + 2*60 (``EXTRA_SCORE_DISTR_RADIUS``=60),
    from the perspective of the player to move; the actual score's bucket
    carries 100 (percent) and the rest 0, except integer komi may split the
    mass between two adjacent buckets. Dividing by the sum yields the
    soft-cross-entropy target.
    """
    s = score_distr.astype(np.float32)
    total = s.sum()
    if total <= 0:
        return np.full_like(s, 1.0 / s.size)
    return s / total
