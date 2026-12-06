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

"""Loader conformance tests: STARGO npzs decoding vs the KataGo format spec.

Ground truth references (KataGo master, fetched via git clone — MIT license,
Copyright 2025 David J Wu ("lightvector") and/or other authors,
https://github.com/lightvector/KataGo):

  - ``cpp/dataio/trainingwrite.h``    — authoritative field/channel docs
    (policyTargetsNCMove C0=this turn / C1=next turn; globalTargetsNC C0-3
    win/loss/noresult/score; valueTargetsNCHW C4=area [-120,120];
    scoreDistrN 842 buckets, peak=100 percent)
  - ``cpp/dataio/trainingwrite.cpp``  — ``packBits()``: bits packed
    big-endian within each byte (point i -> bit 7 - i%8)
  - ``python/katago/train/data_processing_pytorch.py`` — official loader:
    ``np.unpackbits(packed, axis=2)`` with numpy's DEFAULT ("big") bitorder

Run:
    cd trainer && PYTHON_GIL=0 python tests/test_katago_loader.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from stargo.data.katago import (
    MOVES,
    normalize_policy,
    score_distribution,
    unpack_binary_planes,
    value_target_scalar,
    win_loss_value,
)


def katago_pack_bits(floats: np.ndarray) -> np.ndarray:
    """Python port of KataGo's ``packBits`` (cpp/dataio/trainingwrite.cpp).

    Packs 0/1 floats into uint8, big-endian within each byte: element i of a
    plane goes to bit ``7 - (i % 8)`` of byte ``i // 8``; the tail is
    zero-padded to a round byte. Used here as the round-trip ground truth.
    """
    n = floats.shape[-1]
    out = np.zeros(floats.shape[:-1] + ((n + 7) // 8,), dtype=np.uint8)
    for i in range(n):
        out[..., i >> 3] |= floats[..., i].astype(np.uint8) << (7 - (i & 7))
    return out


def test_roundtrip_big_endian() -> None:
    """unpack_binary_planes must exactly invert KataGo's packBits."""
    rng = np.random.default_rng(7)
    planes = (rng.random((4, 22, 361)) > 0.85).astype(np.float32)
    packed = katago_pack_bits(planes)
    assert packed.shape == (4, 22, 46)
    unpacked = unpack_binary_planes(packed)
    assert unpacked.shape == (4, 22, 19, 19)
    assert np.array_equal(unpacked.reshape(4, 22, 361), planes), (
        "unpack must exactly invert KataGo packBits (big-endian within byte)"
    )

    # The historical little-endian unpacker scrambled each 8-point group —
    # demonstrate the bug is real with a single-bit case.
    one = np.zeros((1, 1, 361), np.float32)
    one[0, 0, 0] = 1.0
    p = katago_pack_bits(one)
    assert p[0, 0, 0] == 0x80, "point 0 must land on bit 7 (MSB)"
    little = np.unpackbits(p, axis=-1, bitorder="little")[0, 0, :361]
    assert little[0] == 0.0 and little[7] == 1.0, (
        "little-endian unpack would place point 0 at index 7 (scrambled)"
    )
    print("✓ roundtrip: big-endian packBits <-> unpack_binary_planes exact")


def test_policy_channel0() -> None:
    """policyTargetsNCMove: C0 = this turn (the EI target), C1 = next turn."""
    pol = np.zeros((2, MOVES), np.int16)
    pol[0, 10] = 8  # this-turn visits peaked at move 10
    pol[1, 20] = 99  # next-turn visits peaked elsewhere
    # Single sample (2, 362) -> channel-selected (362,) distribution.
    dist = normalize_policy(pol)
    assert dist.shape == (MOVES,)
    assert np.argmax(dist) == 10, "default channel must be C0 (this turn)"
    # C1 is selectable (e.g. for a future next-move auxiliary target).
    dist_next = normalize_policy(pol, channel=1)
    assert np.argmax(dist_next) == 20

    # Batched form selects C0 for every row.
    poln = np.zeros((5, 2, MOVES), np.int16)
    poln[:, 0, 3] = 4
    poln[:, 1, :] = 1
    distn = normalize_policy(poln)
    assert distn.shape == (5, MOVES)
    assert np.all(np.argmax(distn, axis=1) == 3)

    # KataGo writes all-1s uniform dummies for null/zero-weight targets.
    dummy = np.ones((3, 2, MOVES), np.int16)
    dd = normalize_policy(dummy)
    assert np.allclose(dd.sum(axis=1), 1.0)
    print("✓ normalize_policy: C0 this-turn semantics + uniform dummy fallback")


def test_value_targets() -> None:
    """Primary value target = win - loss (globalTargetsNC C0-C1, per-move POV)."""
    gt = np.zeros(64, np.float32)  # user data is format v2: 64 channels
    gt[0] = 0.7
    gt[1] = 0.2
    assert abs(win_loss_value(gt) - 0.5) < 1e-6

    # Fallback: valueTargetsNCHW C4 (final area/territory [-120,120]) mean.
    vt = np.zeros((5, 19, 19), np.int8)
    vt[4] = 60
    assert abs(value_target_scalar(vt) - 0.5) < 1e-6
    # C4 must NOT be mixed with the other four channels (old bug).
    vt2 = np.zeros((5, 19, 19), np.int8)
    vt2[0] = -120
    assert abs(value_target_scalar(vt2)) < 1e-6, "ownership channel must not leak in"
    print("✓ value targets: win-loss (C0-C1) primary + C4 fallback, no channel mixing")


def test_score_distribution() -> None:
    """scoreDistrN: 842 int8 percent buckets, peak=100 -> soft-CE distribution."""
    sd = np.zeros(842, np.int8)
    sd[100] = 100
    d = score_distribution(sd)
    assert abs(d.sum() - 1.0) < 1e-5 and np.argmax(d) == 100
    # Integer-komi split across two adjacent buckets normalises too.
    sd2 = np.zeros(842, np.int8)
    sd2[100] = 60
    sd2[101] = 40
    d2 = score_distribution(sd2)
    assert abs(d2.sum() - 1.0) < 1e-5
    print("✓ score_distribution: 842-bucket percent -> distribution (peak + split)")


if __name__ == "__main__":
    test_roundtrip_big_endian()
    test_policy_channel0()
    test_value_targets()
    test_score_distribution()
    print("\nAll loader conformance tests passed (vs KataGo master, MIT).")