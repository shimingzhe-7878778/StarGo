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

"""Tests for the two-phase VRAM auto-batch calibration (2026-12-19 fix).

The old logic ran a doubling grid and settled for ``last_fitting * 0.85``:
with the user's real calibration log (2048 -> 16.1 GB peak, 4096 -> OOM,
20 GB target, 22.9 GB free) it chose 1740 and left ~25 % of the target
unused even though VRAM was plentiful. ``_refine_toward_target`` now
interpolates + binary-searches toward the target, probe-verified.

These tests drive the helper with a synthetic linear peak(batch) model
fitted from the user's actual probe numbers — no GPU required.

Run: PYTHON_GIL=0 python tests/test_auto_batch.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stargo.trainer import _refine_toward_target

PASS = 0
GB = 2**30


def check(name: str, cond: bool, detail: str = ""):
    global PASS
    assert cond, f"FAIL: {name} {detail}"
    PASS += 1
    print(f"  ok {name}" + (f" ({detail})" if detail else ""))


# Peak model fitted from the 2026-12-19 user log:
#   1024 -> 8.3 GB, 2048 -> 16.1 GB  =>  slope ≈ 7.62 MB/sample,
#   intercept ≈ 0.52 GB (model+optimizer+fragmentation overhead).
SLOPE = 7.62 * 2**20
INTERCEPT = 0.52 * GB


def make_probe(hard_limit: float):
    """Fake allocator: peak = INTERCEPT + SLOPE*b; OOM above hard_limit."""

    def probe(b: int) -> float:
        peak = INTERCEPT + SLOPE * b
        if peak > hard_limit:
            raise RuntimeError("CUDA out of memory. Tried to allocate ...")
        return peak

    return probe


def doubling_fits(target: float):
    """Phase-1 grid results up to the first size that exceeds/OOMs target."""
    fitting, upper = [], None
    b = 16
    while b <= 1 << 20:
        peak = INTERCEPT + SLOPE * b
        if peak > target:  # treat as the bracket end (grid stops here)
            upper = b
            break
        fitting.append((b, peak))
        b *= 2
    return fitting, upper


def main():
    print("=== auto-batch refinement tests (_refine_toward_target) ===")

    # [1] The user's exact scenario: 20 GB target, 23 GB hard limit
    #     (4096 OOMs the way it did on the real run).
    target, hard = 20 * GB, 23 * GB
    fitting, upper = doubling_fits(target)
    check("grid: 2048 fits, 4096 is the bracket end", fitting[-1][0] == 2048 and upper == 4096,
          f"best={fitting[-1][0]}, upper={upper}")
    best, peak = _refine_toward_target(fitting, target, upper, make_probe(hard))
    true_max = int((target - INTERCEPT) / SLOPE)  # ≈ 2556
    check("refined beyond the coarse grid (old logic: 1740)", best > 2400, f"best={best}")
    check("refined result is probe-verified within target", peak <= target,
          f"peak={peak / GB:.2f}GB")
    check("refined result near the true maximum (binary tol ~3%)",
          true_max * 0.97 <= best <= true_max + max(8, true_max // 32) + 1,
          f"best={best}, true_max≈{true_max}")
    old_choice = int(2048 * 0.85)
    check("fills the target instead of undershooting", best > old_choice * 1.3,
          f"{best} vs old {old_choice}")

    # [2] No bracket end (grid never OOMed/exceeded) → nothing to refine.
    best2, peak2 = _refine_toward_target(fitting, target, None, make_probe(hard))
    check("upper=None returns the grid best unchanged", best2 == 2048 and peak2 == fitting[-1][1])

    # [3] Single fitting probe (no linear model possible) → pure binary search.
    best3, _ = _refine_toward_target([(2048, INTERCEPT + SLOPE * 2048)], target, 4096,
                                     make_probe(hard))
    check("single probe still refines via binary search", best3 > 2400, f"best={best3}")

    # [4] Interpolation estimate OOMs (hard limit below the estimate) →
    #     bracket shrinks to the estimate, binary search still lands on a fitter.
    best4, peak4 = _refine_toward_target(fitting, target, 4096, make_probe(18 * GB))
    check("OOM at the estimate degrades to binary search", peak4 <= target and best4 > 2048,
          f"best={best4}")

    # [5] Non-OOM RuntimeErrors propagate (never silently swallowed).
    def bad_probe(b):
        raise RuntimeError("some unrelated cuda error")

    try:
        _refine_toward_target(fitting, target, 4096, bad_probe)
        check("non-OOM error propagates", False)
    except RuntimeError as e:
        check("non-OOM error propagates", "unrelated" in str(e))

    print(f"✓ all {PASS} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())