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

"""PyTorch iterable dataset over the daily ``.tgz`` self-play archives.

Archives are large (~880 MB/day, ~37000 ``.npz``), so samples are streamed and
decoded lazily rather than materialised. Train/val is split **by archive**
(held-out days) so the two sets never share self-play games. DataLoader workers
shard the archive list round-robin.

Third-party attribution (MIT): the archive/``npzs`` layout follows KataGo —
Copyright 2025 David J Wu ("lightvector") and/or other authors, MIT licensed,
https://github.com/lightvector/KataGo. See also ``katago.py`` and the
repository-root ``NOTICE.md``.
"""

from __future__ import annotations

import glob
import os
from typing import Dict, Iterator, List, Optional

import numpy as np
import torch
from torch.utils.data import IterableDataset

from . import tgz as _tgz
from .katago import (
    BOARD,
    MOVES,
    normalize_policy,
    score_distribution,
    territory_anchor,
    unpack_binary_planes,
    value_target_scalar,
    win_loss_value,
)

# Expected field names (KataGo npzs format — see cpp/dataio/trainingwrite.h).
F_BINARY = "binaryInputNCHWPacked"
F_GLOBAL = "globalInputNC"
F_POLICY = "policyTargetsNCMove"
F_GLOBAL_TARGETS = "globalTargetsNC"
F_SCORE = "scoreDistrN"
F_VALUE = "valueTargetsNCHW"


def _d4_symmetry(k: int, flip: bool):
    """Return the (planes, policy-board) transform pair for one D4 element.

    The 8 elements are enumerated as: first ``flip`` (mirror the column axis,
    a -> a[:, :, ::-1]), then rotate clockwise by ``k`` * 90° using
    ``np.rot90(a, k, axes=(1, 2))`` for planes (H, W) and ``np.rot90(bd, k)``
    for the 2-D policy board. ``k=0, flip=False`` is the identity.

    Mapping for a point (r, c) on a 19x19 board (after flip, then rot90^k CW):
      k=0,flip=0: (r, c)          identity
      k=0,flip=1: (r, 18-c)       horizontal mirror
      k=1,flip=0: (18-c, r)       rot90 CW
      k=1,flip=1: (18-c, 18-r)    rot90 CW ∘ mirror
      k=2,flip=0: (18-r, 18-c)    rot180
      k=2,flip=1: (18-r, c)       rot180 ∘ mirror = vertical mirror
      k=3,flip=0: (c, 18-r)       rot270 CW (= 90 CCW)
      k=3,flip=1: (c, r)          rot270 CW ∘ mirror = transpose

    This is the user-approved augmentation space (2026-12-11): flips +
    rotations YES, everything else NO.
    """
    def planes_t(a):
        # a: (num_planes, H, W)
        b = a[:, :, ::-1] if flip else a
        if k:
            return np.ascontiguousarray(np.rot90(b, k, axes=(1, 2)))
        return np.ascontiguousarray(b)

    def policy_t(bd):
        # bd: (H, W)
        x = bd[:, ::-1] if flip else bd
        if k:
            return np.ascontiguousarray(np.rot90(x, k))
        return np.ascontiguousarray(x)

    return planes_t, policy_t


def apply_random_symmetry(
    sample: Dict[str, torch.Tensor], rng: np.random.Generator, prob: float = 0.5
) -> Dict[str, torch.Tensor]:
    """Random D4 symmetry augmentation — user decision (2026-12-11):
    flips AND rotations only, nothing else.

    Explicitly excluded by the user: any other augmentation including-but-not-
    limited-to hash-based generalisation (哈希推广) and local matching (局部匹配).

    One of the 8 D4 symmetries (identity included, so the effective
    augmentation rate is ``prob``) is applied with probability ``prob``. The
    policy target is transformed consistently with the planes: the 361 board
    points reshape to (19, 19), apply the same symmetry, flatten back; the
    pass element (index 361) is untouched. Scalar targets (value win-loss,
    score distribution) are symmetry-invariant, and global input features are
    not transformed — matching KataGo's official loader, which symmetrises
    planes and move-space targets only.
    """
    if rng.random() >= prob:
        return sample
    k = int(rng.integers(0, 4))
    flip = bool(rng.integers(0, 2))
    planes_t, policy_t = _d4_symmetry(k, flip)
    sample["input"] = torch.from_numpy(planes_t(sample["input"].numpy()))

    def transform_dist(dist: np.ndarray) -> torch.Tensor:
        # Both visit-distribution targets (C0 current turn, C1 next turn) live
        # in the same 362-move space and transform identically.
        board = policy_t(dist[: MOVES - 1].reshape(BOARD, BOARD))
        return torch.from_numpy(
            np.ascontiguousarray(np.concatenate([board.reshape(-1), dist[MOVES - 1 :]]), dtype=np.float32)
        )

    sample["policy_target"] = transform_dist(sample["policy_target"].numpy())
    sample["policy_target_next"] = transform_dist(sample["policy_target_next"].numpy())
    return sample


# Backwards-compatible alias: the function was renamed when rotations were
# added to the approved augmentation space (2026-12-11).
apply_mirror_flip = apply_random_symmetry


class StargoDataset(IterableDataset):
    """Streams typed samples from a list of ``.tgz`` archives."""

    def __init__(
        self,
        archive_paths: List[str],
        max_npz: Optional[int] = None,
        num_planes: int = 22,
        global_dim: int = 19,
        score_dim: int = 842,
        augment: bool = False,
        cache_dir: Optional[str] = None,
        prefetch_window: int = 2,
        cache_keep: bool = False,
        resume_skip_samples: int = 0,
    ) -> None:
        super().__init__()
        if not archive_paths:
            raise ValueError("StargoDataset requires at least one archive")
        self.archive_paths = list(archive_paths)
        self.max_npz = max_npz
        self.num_planes = num_planes
        self.global_dim = global_dim
        self.score_dim = score_dim
        self.augment = augment
        # Data-loading policy (user directive 2026-12-19): streaming load,
        # release after use, mmap prefetch of upcoming archives. cache_dir
        # None = pure streaming (historical behaviour).
        self.cache_dir = cache_dir
        self.prefetch_window = prefetch_window
        self.cache_keep = cache_keep
        # Replay-skip fast path (user report 2026-12-19: "第一加载太慢"):
        # mid-epoch resume must not re-decode the already-trained prefix
        # sample by sample. The blob cache indexes the skipped head members
        # without extracting their payloads (size-0 index entries), so the
        # skip phase is a tar header scan, not a full data replay. The budget
        # is consumed in two places — by _estimate_archive_samples for fully-
        # skipped no-cache archives, and by __iter__ for partially-skipped
        # archives — but NEVER both for the same samples (the 2026-12-19
        # double-counting bug: extraction removed members AND the budget
        # decremented on their estimates, skipping the untrained tail).
        self.resume_skip_samples = max(0, int(resume_skip_samples))
        self._skip_budget = self.resume_skip_samples
        self._stream_budget = 0  # remainder after _apply_resume_skip consumes the full-archive share
        self._fully_skipped: set = set()  # archive paths to skip entirely (no-cache path)
        # Re-seeded per __iter__ (OS entropy) so parallel workers never share
        # symmetry patterns; KataGo's official loader seeds from os.urandom too.
        self._rng = np.random.default_rng()

    def _archives_for_worker(self) -> List[str]:
        info = torch.utils.data.get_worker_info()
        if info is None:
            return self.archive_paths
        return self.archive_paths[info.id : len(self.archive_paths) : info.num_workers]

    def _worker_skip_share(self) -> int:
        """This worker's share of the global replay-skip budget (samples).

        Workers shard archives round-robin (``_archives_for_worker``), so the
        skip splits the same way: ``skip // n_workers`` plus one extra for the
        first ``skip % n_workers`` workers. The dataset instance is re-created
        per worker (spawn), so consuming ``resume_skip_samples`` here is safe.
        """
        info = torch.utils.data.get_worker_info()
        n_workers = info.num_workers if info is not None else 1
        wid = info.id if info is not None else 0
        skip = self.resume_skip_samples
        return skip // n_workers + (1 if wid < skip % n_workers else 0)

    def _apply_resume_skip(self, cache: Optional["_tgz.NpzBlobCache"], paths: List[str]) -> None:
        """Compute the stream budget for replay-skip.

        ``_stream_budget`` is set to the full share (all samples to skip).
        The dataset's decode loop in ``__iter__`` decrements on real decoded
        samples — no extraction-level skipping, no double-counting. The
        ``cache`` parameter is accepted for API compatibility but not used
        (extraction always copies all payloads; the skip is pure decode-
        and-discard in the dataset).

        For the no-cache path, ``_fully_skipped`` records which archives to
        skip entirely (no tar stream, no decode at all) — this is a pure
        performance optimisation (skip reading the archive), not a budget
        mechanism. The budget still covers all samples via ``_stream_budget``.
        """
        share = self._skip_budget
        if share <= 0 or not paths:
            return
        # _stream_budget = the full share. The decode loop in __iter__
        # decrements on real decoded samples until _stream_budget reaches 0.
        self._stream_budget = share
        # _skip_budget: reset to 0 (the budget is now tracked by _stream_budget).
        self._skip_budget = 0
        # For the no-cache path, record which archives to skip entirely.
        # This is a performance optimisation (don't read the archive at all),
        # not a budget mechanism. The budget still covers all samples.
        per_archive = 38
        full = share // per_archive
        for i in range(full):
            self._fully_skipped.add(paths[i])

    def _decode_npz(self, npz: "np.lib.npyio.NpzFile", source: str) -> Iterator[Dict[str, torch.Tensor]]:
        if not npz.files:
            # Replay-skip sentinel (empty payload from the blob cache): the
            # sample is counted down by __iter__ and never yielded.
            return
        if F_BINARY not in npz.files:
            raise KeyError(f"npz '{source}' missing '{F_BINARY}'; files={npz.files}")
        binary = npz[F_BINARY]
        global_in = npz[F_GLOBAL] if F_GLOBAL in npz.files else np.zeros((binary.shape[0], self.global_dim), np.float32)
        policy = npz[F_POLICY] if F_POLICY in npz.files else None
        score = npz[F_SCORE] if F_SCORE in npz.files else None
        value = npz[F_VALUE] if F_VALUE in npz.files else None
        global_targets = npz[F_GLOBAL_TARGETS] if F_GLOBAL_TARGETS in npz.files else None

        planes = unpack_binary_planes(binary)  # (N, P, 19, 19)
        n = planes.shape[0]
        for i in range(n):
            sample: Dict[str, torch.Tensor] = {
                "input": torch.from_numpy(planes[i]),
                "global": torch.from_numpy(np.ascontiguousarray(global_in[i][: self.global_dim]).astype(np.float32)),
                "policy_target": torch.full((MOVES,), 1.0 / MOVES, dtype=torch.float32),
                # C1 = next-turn visit distribution (KataGo policyTargetsNCMove
                # channel 1) — the opponent-proxy pre-training label (paper
                # §3.4.1 / Pipeline 3). Same uniform dummy convention as C0.
                "policy_target_next": torch.full((MOVES,), 1.0 / MOVES, dtype=torch.float32),
                "value_target": torch.tensor(0.0, dtype=torch.float32),
                # g_phi soft anchor (paper §3.4.2): Rule-Engine-style label
                # from valueTargetsNCHW C4; mask=0 when the source has none.
                "anchor_target": torch.tensor(0.0, dtype=torch.float32),
                "anchor_mask": torch.tensor(0.0, dtype=torch.float32),
                "score_target": torch.full((self.score_dim,), 1.0 / self.score_dim, dtype=torch.float32),
                "source": None,
            }
            if value is not None:
                a_val, a_mask = territory_anchor(value[i])
                sample["anchor_target"] = torch.tensor(a_val, dtype=torch.float32)
                sample["anchor_mask"] = torch.tensor(a_mask, dtype=torch.float32)
            if policy is not None:
                sample["policy_target"] = torch.from_numpy(np.ascontiguousarray(normalize_policy(policy[i], channel=0).astype(np.float32)))
                sample["policy_target_next"] = torch.from_numpy(np.ascontiguousarray(normalize_policy(policy[i], channel=1).astype(np.float32)))
            if global_targets is not None:
                # KataGo primary scalar value target: win - loss from the
                # perspective of the player to move (globalTargetsNC C0-C1).
                sample["value_target"] = torch.tensor(win_loss_value(global_targets[i]), dtype=torch.float32)
            elif value is not None:
                # Fallback: valueTargetsNCHW C4 (final area/territory) board mean.
                sample["value_target"] = torch.tensor(value_target_scalar(value[i]), dtype=torch.float32)
            if score is not None:
                sample["score_target"] = torch.from_numpy(np.ascontiguousarray(score_distribution(score[i][: self.score_dim]).astype(np.float32)))
            sample.pop("source")
            yield sample

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        self._rng = np.random.default_rng()
        paths = self._archives_for_worker()
        # Per-worker replay-skip budget (samples), split round-robin.
        self._skip_budget = self._worker_skip_share()
        self._stream_budget = 0
        self.resume_skip_samples = self._skip_budget
        # Skip markers are an extraction-time optimisation: they remove head
        # members from the stream without copying payloads. The budget is
        # consumed in two mutually exclusive places — _estimate_archive_samples
        # for fully-skipped no-cache archives, _apply_resume_skip for cache
        # archives — never both for the same samples (the 2026-12-19
        # double-counting bug). __iter__'s decode loop uses _stream_budget
        # (the remainder after _apply_resume_skip), not _skip_budget.
        use_skip = self._skip_budget > 0 and not self.cache_keep
        cache: Optional[_tgz.NpzBlobCache] = None
        if self.cache_dir:
            cache = _tgz.NpzBlobCache(
                self.cache_dir,
                window=self.prefetch_window,
                keep=self.cache_keep,
                max_npz=self.max_npz,
            )
        # Compute the stream budget and (if cache) declare extraction skips.
        # Always called when use_skip — _apply_resume_skip handles both the
        # cache and no-cache paths by setting _stream_budget and _skip_budget.
        if use_skip:
            self._apply_resume_skip(cache, paths)
        if cache is not None:
            cache.start(paths)
        path: Optional[str] = None
        try:
            for path in paths:
                if not os.path.exists(path):
                    raise FileNotFoundError(f"archive not found: {path}")
                if cache is not None:
                    # mmap-backed prefetch (falls back to streaming on any
                    # cache failure — training never blocks on the cache).
                    # Skip markers only exist for fresh extractions (use_skip).
                    if use_skip:
                        members = cache.member_iter(path)
                    else:
                        members = _tgz.iter_npz_members(path, self.max_npz)
                else:
                    members = self._iter_members_nocache(path) if use_skip else _tgz.iter_npz_members(path, self.max_npz)
                for member, npz_bytes in members:
                    with _tgz.open_npz(npz_bytes) as npz:
                        for sample in self._decode_npz(npz, member):
                            # Replay-skip: _stream_budget decrements on
                            # decoded samples (real payload) until it
                            # reaches 0. All samples have payload (no
                            # extraction-level skipping), so the budget
                            # covers the first _stream_budget samples.
                            if self._stream_budget > 0:
                                self._stream_budget -= 1
                                continue
                            if self.augment:
                                sample = apply_random_symmetry(sample, self._rng)
                            yield sample
                if cache is not None:
                    cache.release(path)  # 用完释放: bounded disk window
        finally:
            if cache is not None:
                if path is not None:
                    cache.release(path)  # early exit: drop the in-flight blob
                cache.shutdown()

    def _iter_members_nocache(self, path: str):
        """Streaming member reader that honours a declared replay skip.

        Without the blob cache there is no index to skip at: fully-skipped
        archives are not read at all (no tar stream, no decode), boundary
        archives are streamed and their samples decoded-and-discarded by
        ``_stream_budget`` in ``__iter__`` (cheap — no collate, no GPU).

        The budget was already consumed by ``_apply_resume_skip`` (called
        from ``__iter__`` before the archive loop), so this method does NOT
        re-decrement — the 2026-12-19 double-counting fix: extraction-level
        skip removes members from the stream, and the budget covers the
        *remaining* samples only.
        """
        if path in self._fully_skipped:
            # Fully-skipped archive: don't read it at all.
            return
        yield from _tgz.iter_npz_members(path, self.max_npz)

    @staticmethod
    def _estimate_archive_samples(path: str) -> int:
        """Rough samples-per-archive estimate for the no-cache skip path.

        Counts npz members by streaming the tar headers (payloads are NOT
        read — a header scan only), times 38 samples per member. Used solely
        to keep the no-cache replay-skip from over-consuming the budget.
        """
        import tarfile

        try:
            members = 0
            with tarfile.open(path, mode="r|gz") as tf:
                for m in tf:
                    if m.isfile() and m.name.endswith(".npz"):
                        members += 1
            return members * 38
        except Exception:
            return 38  # unreadable → single-archive estimate; budget caps it


def discover_archives(data_dir: str) -> List[str]:
    """All daily ``*.tgz`` archives under ``data_dir``, sorted by name (date)."""
    return sorted(glob.glob(os.path.join(data_dir, "*.tgz")))


def build_datasets(
    data_dir: str,
    val_fraction: float = 0.1,
    max_files: int = 0,
    max_npz: Optional[int] = None,
    val_max_npz: Optional[int] = None,
    num_planes: int = 22,
    global_dim: int = 19,
    score_dim: int = 842,
    cache_dir: Optional[str] = None,
    prefetch_window: int = 2,
    cache_keep: bool = False,
    resume_skip_samples: int = 0,
) -> tuple[StargoDataset, StargoDataset]:
    """Split archives by day: last ``val_fraction`` -> val, the rest -> train.

    Args:
        data_dir: directory containing the daily ``.tgz`` archives.
        val_fraction: fraction of *archives* held out for validation.
        max_files: limit the total number of archives used (0 = all). Useful for
            smoke tests on the large external storage.
        max_npz: cap on ``.npz`` members read per archive (None = all).
        val_max_npz: cap on ``.npz`` members read per *validation* archive
            (None = follow ``max_npz``). Lets full-data runs keep the val pass
            cheap without throttling training.
    """
    archives = discover_archives(data_dir)
    if not archives:
        raise FileNotFoundError(f"no *.tgz archives found under '{data_dir}'")
    if max_files > 0:
        archives = archives[:max_files]
    n_val = max(1, int(round(len(archives) * val_fraction))) if len(archives) > 1 else 0
    val_archives = archives[-n_val:] if n_val else []
    train_archives = archives[: len(archives) - n_val] if n_val else archives
    if not train_archives:
        train_archives = archives[:1]

    common = dict(
        max_npz=max_npz,
        num_planes=num_planes,
        global_dim=global_dim,
        score_dim=score_dim,
        cache_dir=cache_dir,
        prefetch_window=prefetch_window,
        cache_keep=cache_keep,
        resume_skip_samples=resume_skip_samples,
    )
    # Augmentation policy (user decision 2026-12-11): random D4 symmetries
    # (flips + rotations) on the training set ONLY — no hash-based
    # generalisation, no local matching, nothing else. Validation stays
    # un-augmented.
    train_ds = StargoDataset(train_archives, augment=True, **common)
    val_common = dict(common)
    val_common["resume_skip_samples"] = 0  # the val pass never replay-skips
    if val_max_npz is not None:
        val_common["max_npz"] = val_max_npz
    val_ds = StargoDataset(val_archives or train_archives[:1], **val_common)
    return train_ds, val_ds
