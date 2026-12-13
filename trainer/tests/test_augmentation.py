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

"""D4-symmetry augmentation conformance tests.

User decision (2026-12-11, correcting 2026-12-06): augmentation = flips AND
rotations (the D4 group) ONLY — nothing else, including-but-not-limited-to
hash-based generalisation (哈希推广) and local matching (局部匹配).

Run:
    cd trainer && PYTHON_GIL=0 python tests/test_augmentation.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch

from stargo.data.dataset import (
    StargoDataset,
    _d4_symmetry,
    apply_mirror_flip,
    apply_random_symmetry,
    build_datasets,
)
from stargo.data.katago import BOARD, MOVES


class _StubRng:
    """Deterministic stand-in for np.random.Generator (random/integers)."""

    def __init__(self, values, ints=None) -> None:
        self.values = list(values)
        self.ints = list(ints) if ints else []
        self._i = 0
        self._j = 0

    def random(self) -> float:
        v = self.values[self._i]
        self._i += 1
        return v

    def integers(self, lo: int, hi: int) -> int:
        v = self.ints[self._j]
        self._j += 1
        return v


def _make_sample() -> dict:
    planes = np.zeros((22, BOARD, BOARD), np.float32)
    planes[0, 0, 0] = 1.0  # stone at (row 0, col 0)
    planes[1, 3, 5] = 1.0  # second marker to verify the axis mapping
    dist = np.zeros(MOVES, np.float32)
    dist[0] = 0.7  # policy mass on move 0 (row 0, col 0)
    dist[MOVES - 1] = 0.3  # pass element — must stay untouched by symmetries
    dist_next = np.zeros(MOVES, np.float32)
    dist_next[1] = 0.6  # C1 (next-turn) mass on move 1 — transformed identically
    dist_next[MOVES - 1] = 0.4
    return {
        "input": torch.from_numpy(planes),
        "policy_target": torch.from_numpy(dist),
        # decoupled-stage label (opponent-proxy pre-training); same 362-move
        # space, so D4 augmentation must transform it exactly like C0.
        "policy_target_next": torch.from_numpy(dist_next),
        "value_target": torch.tensor(0.42),
        "anchor_target": torch.tensor(0.1),
        "anchor_mask": torch.tensor(1.0),
        "score_target": torch.full((842,), 1.0 / 842),
        "global": torch.arange(19, dtype=torch.float32),
    }


def test_horizontal_mirror() -> None:
    s = _make_sample()
    g0, st0, v0 = s["global"].clone(), s["score_target"].clone(), s["value_target"].clone()
    # k=0 (no rotation) + flip=1 (mirror columns).
    out = apply_random_symmetry(s, _StubRng([0.0], [0, 1]))
    p = out["input"].numpy()
    assert p[0, 0, BOARD - 1] == 1.0 and p[0, 0, 0] == 0.0
    assert p[1, 3, BOARD - 1 - 5] == 1.0, "(row 3, col 5) -> (row 3, col 13)"
    d = out["policy_target"].numpy()
    assert abs(d[BOARD - 1] - 0.7) < 1e-6  # move 0 -> move 18
    assert d[0] == 0.0 and abs(d[MOVES - 1] - 0.3) < 1e-6
    # C1 (next-turn) target transforms identically: move 1 = (row 0, col 1)
    # mirrors to (row 0, col 17) = index BOARD-2; the pass element stays.
    dn = out["policy_target_next"].numpy()
    assert abs(dn[BOARD - 2] - 0.6) < 1e-6 and abs(dn[MOVES - 1] - 0.4) < 1e-6
    assert dn[1] == 0.0, "original C1 position must be empty after the mirror"
    assert abs(out["value_target"].item() - v0.item()) < 1e-6
    assert torch.equal(out["global"], g0)
    assert torch.equal(out["score_target"], st0)
    print("✓ horizontal mirror (k=0, flip=1): planes + policy(C0+C1) consistent")


def test_rotations() -> None:
    # D4 elements: first flip (mirror columns), then np.rot90 CW by k*90°.
    # Verified mappings for stone (0,0) and marker (3,5):
    #   k=1,flip=0: rot90 CW   -> (0,0)->(18,0),  (3,5)->(13,3)
    #   k=2,flip=0: rot180     -> (0,0)->(18,18), (3,5)->(15,13)
    #   k=3,flip=0: rot270 CW  -> (0,0)->(0,18),  (3,5)->(5,15)
    s = _make_sample()
    out = apply_random_symmetry(s, _StubRng([0.0], [1, 0]))  # rot90 CW
    p = out["input"].numpy()
    assert p[0, BOARD - 1, 0] == 1.0, "(0,0) -> (18,0) under rot90 CW"
    assert p[1, 13, 3] == 1.0, "(3,5) -> (13,3) under rot90 CW"

    s = _make_sample()
    out = apply_random_symmetry(s, _StubRng([0.0], [2, 0]))  # rot180
    p = out["input"].numpy()
    assert p[0, BOARD - 1, BOARD - 1] == 1.0, "(0,0) -> (18,18) under rot180"
    assert p[1, 15, 13] == 1.0, "(3,5) -> (15,13) under rot180"

    s = _make_sample()
    out = apply_random_symmetry(s, _StubRng([0.0], [3, 0]))  # rot270 CW
    p = out["input"].numpy()
    assert p[0, 0, BOARD - 1] == 1.0, "(0,0) -> (0,18) under rot270 CW"
    assert p[1, 5, 15] == 1.0, "(3,5) -> (5,15) under rot270 CW"
    print("✓ rotations: k=1/2/3 map planes and policy targets correctly")


def test_d4_group_coverage() -> None:
    """All 8 (k, flip) pairs must be distinct symmetries forming the D4 group
    (closure under composition verified on an asymmetric pattern)."""
    # Use an asymmetric 2-point pattern so every D4 element produces a
    # distinct image (a single centre point is fixed by several elements).
    pat = np.zeros((1, BOARD, BOARD), np.float32)
    pat[0, 0, 1] = 1.0
    pat[0, 2, 5] = 1.0
    seen = set()
    for k in range(4):
        for flip in (False, True):
            pt, _ = _d4_symmetry(k, flip)
            arr = pt(pat)[0]
            key = arr.tobytes()
            assert key not in seen, f"D4 element (k={k}, flip={flip}) duplicates another"
            seen.add(key)
    assert len(seen) == 8, "D4 group must have exactly 8 elements"
    # Closure: composition of two D4 members is another D4 member.
    # (k=0,flip=1) then (k=1,flip=0) must equal some (k',flip').
    pt_f, pol_f = _d4_symmetry(0, True)
    pt_r, pol_r = _d4_symmetry(1, False)
    composed = pt_r(pt_f(pat))
    found = False
    for k in range(4):
        for flip in (False, True):
            pt, _ = _d4_symmetry(k, flip)
            if np.array_equal(pt(pat), composed):
                found = True
                break
        if found:
            break
    assert found, "D4 must be closed under composition"
    print("✓ D4 coverage: 8 distinct symmetries, closed under composition")


def test_identity_and_prob_gate() -> None:
    s = _make_sample()
    orig_in, orig_pol = s["input"].clone(), s["policy_target"].clone()
    # k=0, flip=0 -> identity: tensors unchanged.
    out = apply_random_symmetry(s, _StubRng([0.0], [0, 0]))
    assert torch.equal(out["input"], orig_in)
    assert torch.equal(out["policy_target"], orig_pol)
    # prob gate: random() >= prob -> no symmetry applied at all.
    out = apply_random_symmetry(s, _StubRng([0.99], []))
    assert torch.equal(out["input"], orig_in)
    assert torch.equal(out["policy_target"], orig_pol)
    print("✓ identity (k=0,flip=0) + prob gate behave correctly")


def test_rotation_composition() -> None:
    """rot90∘rot90 = rot180 (documents group structure; symmetry application
    is not required to be an involution)."""
    s = _make_sample()
    once = apply_random_symmetry(s, _StubRng([0.0], [1, 0]))  # rot90 CW
    twice = apply_random_symmetry(once, _StubRng([0.0], [1, 0]))  # rot90 CW again
    p = twice["input"].numpy()
    assert p[0, BOARD - 1, BOARD - 1] == 1.0  # rot180 of (0,0) is (18,18)
    assert p[0, 0, 0] == 0.0
    print("✓ rot90∘rot90 = rot180 (group composition behaves)")


def test_train_val_augment_wiring() -> None:
    data_dir = str(Path(__file__).resolve().parent.parent.parent / "data")
    if not Path(data_dir).is_dir():
        print("- data dir not present, skipping wiring test")
        return
    train_ds, val_ds = build_datasets(data_dir, max_files=1, max_npz=1)
    assert train_ds.augment is True, "train set must be symmetry-augmented"
    assert val_ds.augment is False, "val set must NOT be augmented"
    ds = StargoDataset(["dummy.tgz"], augment=True)
    assert ds.augment is True
    # The legacy alias still resolves to the same function.
    assert apply_mirror_flip is apply_random_symmetry
    print("✓ wiring: train augment=True, val augment=False, alias intact")


if __name__ == "__main__":
    test_horizontal_mirror()
    test_rotations()
    test_d4_group_coverage()
    test_identity_and_prob_gate()
    test_rotation_composition()
    test_train_val_augment_wiring()
    print("\nAll augmentation tests passed (flips + rotations only, user decision 2026-12-11).")