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
    MOVES,
    normalize_policy,
    score_distribution,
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


class StargoDataset(IterableDataset):
    """Streams typed samples from a list of ``.tgz`` archives."""

    def __init__(
        self,
        archive_paths: List[str],
        max_npz: Optional[int] = None,
        num_planes: int = 22,
        global_dim: int = 19,
        score_dim: int = 842,
    ) -> None:
        super().__init__()
        if not archive_paths:
            raise ValueError("StargoDataset requires at least one archive")
        self.archive_paths = list(archive_paths)
        self.max_npz = max_npz
        self.num_planes = num_planes
        self.global_dim = global_dim
        self.score_dim = score_dim

    def _archives_for_worker(self) -> List[str]:
        info = torch.utils.data.get_worker_info()
        if info is None:
            return self.archive_paths
        return self.archive_paths[info.id : len(self.archive_paths) : info.num_workers]

    def _decode_npz(self, npz: "np.lib.npyio.NpzFile", source: str) -> Iterator[Dict[str, torch.Tensor]]:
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
                "value_target": torch.tensor(0.0, dtype=torch.float32),
                "score_target": torch.full((self.score_dim,), 1.0 / self.score_dim, dtype=torch.float32),
                "source": None,
            }
            if policy is not None:
                sample["policy_target"] = torch.from_numpy(np.ascontiguousarray(normalize_policy(policy[i]).astype(np.float32)))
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
        for path in self._archives_for_worker():
            if not os.path.exists(path):
                raise FileNotFoundError(f"archive not found: {path}")
            for member, npz_bytes in _tgz.iter_npz_members(path, self.max_npz):
                with _tgz.open_npz(npz_bytes) as npz:
                    yield from self._decode_npz(npz, member)


def discover_archives(data_dir: str) -> List[str]:
    """All daily ``*.tgz`` archives under ``data_dir``, sorted by name (date)."""
    return sorted(glob.glob(os.path.join(data_dir, "*.tgz")))


def build_datasets(
    data_dir: str,
    val_fraction: float = 0.1,
    max_files: int = 0,
    max_npz: Optional[int] = None,
    num_planes: int = 22,
    global_dim: int = 19,
    score_dim: int = 842,
) -> tuple[StargoDataset, StargoDataset]:
    """Split archives by day: last ``val_fraction`` -> val, the rest -> train.

    Args:
        data_dir: directory containing the daily ``.tgz`` archives.
        val_fraction: fraction of *archives* held out for validation.
        max_files: limit the total number of archives used (0 = all). Useful for
            smoke tests on the large external storage.
        max_npz: cap on ``.npz`` members read per archive (None = all).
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

    common = dict(max_npz=max_npz, num_planes=num_planes, global_dim=global_dim, score_dim=score_dim)
    train_ds = StargoDataset(train_archives, **common)
    val_ds = StargoDataset(val_archives or train_archives[:1], **common)
    return train_ds, val_ds
