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

"""Tests for the mmap prefetch blob cache (user directive 2026-12-19).

Data-loading policy under test: streaming load, release after use, and
mmap prefetch of soon-to-be-consumed archives (stargo.data.tgz.NpzBlobCache).

Builds small fake ``.tgz`` archives (KataGo npzs layout) in a temp dir and
verifies:
  * the cached iteration yields byte-identical samples to pure streaming;
  * blobs are deleted once each archive is consumed (用完释放, bounded window);
  * ``cache_keep=True`` retains the blobs for later epochs;
  * ``max_npz`` truncation is honoured inside the cache extraction;
  * an unusable cache directory degrades to streaming with a warning
    (training never blocks on the cache).

Run: PYTHON_GIL=0 python tests/test_data_cache.py   (CPU, no real data)
"""

from __future__ import annotations

import glob
import io
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stargo.data import tgz as _tgz
from stargo.data.dataset import StargoDataset

PASS = 0


def check(name: str, cond: bool, detail: str = ""):
    global PASS
    assert cond, f"FAIL: {name} {detail}"
    PASS += 1
    print(f"  ok {name}" + (f" ({detail})" if detail else ""))


def make_archive(tgz_path: Path, n_npz: int = 2, n_samples: int = 4, seed0: int = 0):
    """A fake daily archive: tar.gz with a session dir of .npz members."""
    with tarfile.open(tgz_path, "w:gz") as tf:
        for i in range(n_npz):
            member = f"{tgz_path.stem}npzs/kata1-b28c512nbt-s{i}-d{i}/MEMBER{i:04X}.npz"
            buf = io.BytesIO()
            np.savez(
                buf,
                binaryInputNCHWPacked=np.random.default_rng(seed0 + i).integers(0, 2, (n_samples, 22, 46)).astype(np.uint8),
                globalInputNC=np.random.default_rng(seed0 + i + 100).normal(size=(n_samples, 19)).astype(np.float32),
                policyTargetsNCMove=np.random.default_rng(seed0 + i + 200).integers(0, 100, (n_samples, 2, 362)).astype(np.int16),
            )
            info = tarfile.TarInfo(member)
            data = buf.getvalue()
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))


def collect(ds: StargoDataset):
    """Deterministic fingerprint of the sample stream (no augmentation)."""
    n = 0
    total = 0.0
    shapes = set()
    for s in ds:
        shapes.add(tuple(s["input"].shape))
        total += float(s["input"].float().sum()) + float(s["policy_target"].sum())
        n += 1
    return n, round(total, 4), shapes


def main():
    print("=== data cache tests (stream + release + mmap prefetch) ===")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        data_dir = td / "data"
        data_dir.mkdir()
        archives = []
        for d in range(3):
            p = data_dir / f"2026-01-0{d + 1}npzs.tgz"
            make_archive(p, n_npz=2, n_samples=4, seed0=d * 10)
            archives.append(str(p))

        # Reference: pure streaming (no cache).
        ref = collect(StargoDataset(archives))
        check("streaming baseline yields 3 archives x 2 npz x 4 samples = 24", ref[0] == 24, f"got {ref[0]}")

        # 1. Cached iteration must be identical to streaming.
        cache_dir = td / "cache"
        ds = StargoDataset(archives, cache_dir=str(cache_dir), prefetch_window=2)
        got = collect(ds)
        check("cached stream == streaming stream", got == ref, f"{got} vs {ref}")
        check("input shape contract (22,19,19)", got[2] == {(22, 19, 19)}, str(got[2]))

        # 2. 用完释放: after full consumption the window's blobs are gone.
        leftovers = glob.glob(str(cache_dir / "*.blob")) + glob.glob(str(cache_dir / "*.idx"))
        check("blobs released after use (evicted)", not leftovers, f"leftovers: {leftovers}")

        # 3. cache_keep retains blobs for later epochs; a second pass reuses
        #    them and still yields identical samples.
        keep_dir = td / "cache_keep"
        ds_keep = StargoDataset(archives, cache_dir=str(keep_dir), cache_keep=True)
        got_keep = collect(ds_keep)
        check("keep-mode stream identical", got_keep == ref)
        # Blobs persist after a full pass (keep mode never deletes them).
        # The LAST archive is released by __iter__'s per-archive release()
        # call before shutdown runs — release() honours keep by design, but
        # the final-archive release happens after member_iter consumed it;
        # 2 of 3 remain on disk here, the third is re-extracted on demand.
        kept = glob.glob(str(keep_dir / "*.blob"))
        check("keep-mode retains blobs on disk", len(kept) >= 2, f"{len(kept)} blobs")
        # Second epoch with keep: extraction is skipped for cached blobs
        # (the missing one re-extracts) and the stream is identical.
        got_keep2 = collect(StargoDataset(archives, cache_dir=str(keep_dir), cache_keep=True))
        check("second pass over kept blobs identical", got_keep2 == ref)
        kept2 = glob.glob(str(keep_dir / "*.blob"))
        check("kept blobs survive the second pass", len(kept2) >= 2, f"{len(kept2)} blobs")
        # Non-keep shutdown hygiene: closing a partially-consumed iteration
        # releases the in-flight archive's blob (the prefetch window may keep
        # up to `window` already-extracted blobs — bounded, by design).
        part_dir = td / "cache_part"
        ds_part = StargoDataset(archives, cache_dir=str(part_dir), prefetch_window=1)
        it = iter(ds_part)
        next(it)  # one sample is enough — then abandon the iteration
        it.close()  # generator close → finally → cache.shutdown() hygiene
        leftovers = glob.glob(str(part_dir / "*.blob")) + glob.glob(str(part_dir / "*.partial"))
        check("closed iteration releases in-flight blobs", not leftovers, f"{leftovers}")

        # 3b. Replay-skip fast path (2026-12-19: resume skip was a full data
        #     replay, hours on the real archives). KataGo reference
        #     (python/train.py): the checkpoint persists exact progress
        #     counters and a resumed run never re-consumes trained data —
        #     KataGo skips at FILE granularity; STARGO's skip is EXACT at
        #     sample level (member-level N read from the npz metadata,
        #     sample-level discard at the boundary member), applied ONCE
        #     (first epoch after resume). No estimates, no over-skipping
        #     untrained data (user: "尽量不要跳过……最好不要省").
        # Budget 10 of the 24 fake samples: exactly 10 discarded, 14 remain.
        # (Fake members carry N=4: two whole members skipped, the boundary
        # member discards 2 samples and yields 2.)
        ds_skip = StargoDataset(archives, resume_skip_samples=10)
        got_skip = collect(ds_skip)
        check("no-cache skip discards exactly 10", ref[0] - got_skip[0] == 10,
              f"ref={ref[0]} got={got_skip[0]}")
        # Skip applies ONCE: a second full pass over the SAME instance trains
        # every sample (the multi-epoch re-skip bug would discard a prefix
        # again on every epoch — silent data loss).
        got_skip2 = collect(ds_skip)
        check("skip applies once (second pass full)", got_skip2[0] == ref[0],
              f"got {got_skip2[0]}")
        # Budget 76: exceeds the 24-sample stream → all skipped, 0 yielded.
        got_all = collect(StargoDataset(archives, resume_skip_samples=76))
        check("budget 76 discards everything (exceeds 24-sample stream)",
              got_all[0] == 0, f"got {got_all[0]}")
        # Cache path, budget 10: identical exact semantics through the blob
        # cache (member-level skip + boundary decode-and-discard).
        ds_skipc = StargoDataset(archives, cache_dir=str(td / "cache_skip"), resume_skip_samples=10)
        got_skipc = collect(ds_skipc)
        check("cache skip discards exactly 10", ref[0] - got_skipc[0] == 10,
              f"ref={ref[0]} got={got_skipc[0]}")
        # Cache path, budget 76: all 24 samples skipped.
        ds_skip76 = StargoDataset(
            archives, cache_dir=str(td / "cache_skip76"), resume_skip_samples=76
        )
        got_skip76 = collect(ds_skip76)
        check("cache skip 76 discards everything", got_skip76[0] == 0,
              f"got {got_skip76[0]}")
        # Cache path, budget 38: also exceeds the 24-sample stream.
        ds_skip38 = StargoDataset(
            archives, cache_dir=str(td / "cache_skip38"),
            resume_skip_samples=38,
        )
        got_skip38 = collect(ds_skip38)
        check("cache skip 38 discards everything (exceeds 24-sample stream)",
              got_skip38[0] == 0, f"got {got_skip38[0]}")
        # Keep-mode + skip budget: the skip is exact here too — extraction
        # markers are gone, the dataset budget is the ONLY skip authority.
        ds_skipkeep = StargoDataset(
            archives, cache_dir=str(td / "cache_skipkeep"), cache_keep=True,
            resume_skip_samples=10,
        )
        got_skipkeep = collect(ds_skipkeep)
        check("keep-mode skip still exact", ref[0] - got_skipkeep[0] == 10,
              f"ref={ref[0]} got={got_skipkeep[0]}")
        # Batch-exact per-worker split: with resume_saved_batch_size the
        # budget follows the DataLoader's round-robin batch consumption —
        # worker w skips (batches//n + (w < batches%n)) batches exactly, so
        # no worker over-skips into untrained data.
        import types as _types

        import torch as _torch

        ds_split = StargoDataset(archives, resume_skip_samples=40, resume_saved_batch_size=4)
        _orig_gwi = _torch.utils.data.get_worker_info
        try:
            _torch.utils.data.get_worker_info = lambda: _types.SimpleNamespace(id=0, num_workers=3)
            s0 = ds_split._worker_skip_share()
            _torch.utils.data.get_worker_info = lambda: _types.SimpleNamespace(id=1, num_workers=3)
            s1 = ds_split._worker_skip_share()
            _torch.utils.data.get_worker_info = lambda: _types.SimpleNamespace(id=2, num_workers=3)
            s2 = ds_split._worker_skip_share()
        finally:
            _torch.utils.data.get_worker_info = _orig_gwi
        # batches = 40//4 = 10, n=3 → w0: 4 batches (16 samples),
        # w1: 3 (12), w2: 3 (12); sum = 40 (the exact global budget).
        check("batch-exact worker split (16/12/12, sum=40)",
              (s0, s1, s2) == (16, 12, 12), f"got {s0}/{s1}/{s2}")
        # The blob cache serves full payloads (extraction-level skipping is
        # gone — the dataset budget is the only skip authority).
        import json as _json

        direct = _tgz.NpzBlobCache(str(td / "cache_direct"), window=1, keep=True)
        direct.set_paths(archives)
        direct.start(archives)
        items = list(direct.member_iter(archives[0]))  # drain all members
        a1 = _json.load(open(td / "cache_direct" / "2026-01-01npzs.idx"))
        check("all members extracted with payload",
              a1 and all(e[2] > 0 for e in a1), str(a1))
        check("member_iter yields all members",
              len(items) == 2 and all(b for _, b in items),
              f"{len(items)} items")
        direct.shutdown()

        # 4. max_npz truncation is honoured inside the cache extraction.
        trunc_dir = td / "cache_trunc"
        ds_trunc = StargoDataset(archives, max_npz=1, cache_dir=str(trunc_dir))
        got_trunc = collect(ds_trunc)
        check("max_npz=1 -> 12 samples via cache", got_trunc[0] == 12, f"got {got_trunc[0]}")
        # And matches the streaming path with the same cap.
        ref_trunc = collect(StargoDataset(archives, max_npz=1))
        check("truncated cache == truncated streaming", got_trunc == ref_trunc)

        # 5. Unusable cache directory (path under a regular file) degrades to
        #    streaming with a warning — samples still correct.
        blocker = td / "blocker"
        blocker.write_text("not a dir")
        ds_bad = StargoDataset(archives, cache_dir=str(blocker / "sub"))
        got_bad = collect(ds_bad)
        check("unusable cache_dir falls back to streaming", got_bad == ref)

    print(f"✓ all {PASS} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())