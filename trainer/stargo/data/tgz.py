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

"""Streaming reader for daily ``.tgz`` self-play archives.

Each archive is a tar of gzip-compressed files containing per-session
directories of ``.npz`` samples (KataGo ``npzs`` layout). gzip is not
seekable, so members are read in stream order; we stop once ``max_npz``
``.npz`` members have been collected to keep smoke runs fast on the ~880 MB
archives.

Third-party attribution (MIT): the ``npzs`` archive layout follows KataGo —
Copyright 2025 David J Wu ("lightvector") and/or other authors, MIT licensed,
https://github.com/lightvector/KataGo. See also ``katago.py`` and the
repository-root ``NOTICE.md``.
"""

from __future__ import annotations

import gzip
import io
import os
import tarfile
from typing import Iterator, Optional


def iter_npz_members(
    tgz_path: str, max_npz: Optional[int] = None
) -> Iterator[tuple[str, bytes]]:
    """Yield ``(member_path, npz_bytes)`` for each ``.npz`` in the archive.

    Uses tar **stream mode** (``r|gz``): members are yielded in archive order
    as the gzip stream advances, so stopping at ``max_npz`` decompresses only
    the leading few MB of the ~880 MB archive instead of scanning the whole
    member table (the old ``r:gz`` + ``getmembers()`` path fully decompressed
    every archive per worker per epoch — the dominant training stall).

    Args:
        tgz_path: Path to a ``YYYY-MM-DDnpzs.tgz`` archive.
        max_npz: If set, stop after this many ``.npz`` members (None = all).
    """
    with tarfile.open(tgz_path, mode="r|gz") as tf:
        count = 0
        for member in tf:
            if not member.isfile() or not member.name.endswith(".npz"):
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            data = fobj.read()
            yield member.name, data
            count += 1
            if max_npz is not None and count >= max_npz:
                return


def read_npz_bytes(npz_path: str) -> bytes:
    """Read a standalone ``.npz`` file into memory."""
    with open(npz_path, "rb") as f:
        return f.read()


def open_npz(npz_bytes: bytes) -> "object":
    """Open in-memory ``.npz`` bytes as a numpy NpzFile (lazy arrays)."""
    import numpy as np

    return np.load(io.BytesIO(npz_bytes))


class NpzBlobCache:
    """Windowed mmap-backed prefetch cache over ``.tgz`` archives.

    User directive (2026-12-19): training data is stream-loaded, released
    after use, and soon-to-be-consumed data is prefetched via mmap.

    Mechanism: a single background thread extracts each upcoming archive
    (streaming ``r|gz`` read — bounded memory) into a flat *blob* file
    (concatenated raw ``.npz`` member bytes) plus a JSON *index*
    (member name/offset/size) under ``cache_dir`` (put it on a fast local
    disk; the external archive disk is the slow side). Once an archive's
    blob is ready, the training loop iterates its members as ``mmap``
    slices — no second pass over the 880 MB external-disk gzip stream.

    Lifecycle per archive: ``start(paths)`` prefetches the first
    ``window`` entries; ``member_iter(path)`` waits for that archive's
    extraction (falling back to direct streaming on any failure) and
    submits the archive ``window`` ahead; ``release(path)`` deletes the
    blob+index once the archive has been fully consumed (用完释放 — keeps
    disk usage bounded to ~window archives per worker) unless
    ``keep=True``. ``shutdown()`` cancels pending extractions.

    Each DataLoader worker owns a disjoint round-robin shard of the
    archive list, so workers never collide on cache paths and no locking
    is needed.
    """

    def __init__(
        self,
        cache_dir: str,
        window: int = 2,
        keep: bool = False,
        max_npz: Optional[int] = None,
    ) -> None:
        self.cache_dir = cache_dir
        self.window = max(1, window)
        self.keep = keep
        self.max_npz = max_npz
        self._paths: list = []
        self._futures: dict = {}
        self._extracted: set = set()
        self._skip_samples: dict = {}  # path -> replay-skipped sample budget
        self._pool = None
        self._warned = False
        self._enabled = True

    # -- paths ---------------------------------------------------------------

    def _stem(self, tgz_path: str) -> str:
        import os

        base = os.path.basename(tgz_path)
        if base.endswith(".tgz"):
            base = base[: -len(".tgz")]
        return os.path.join(self.cache_dir, base)

    def _blob(self, tgz_path: str) -> str:
        return self._stem(tgz_path) + ".blob"

    def _index(self, tgz_path: str) -> str:
        return self._stem(tgz_path) + ".idx"

    # -- prefetch thread -----------------------------------------------------

    def start(self, paths) -> None:
        """Create the worker thread and submit the first ``window`` archives."""
        from concurrent.futures import ThreadPoolExecutor

        self.set_paths(paths)
        try:
            import os

            os.makedirs(self.cache_dir, exist_ok=True)
        except OSError as e:
            self._warn(f"cache_dir unusable ({e}); streaming without prefetch")
            self._enabled = False
            return
        self._pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="npz-prefetch"
        )
        for p in self._paths[: self.window]:
            self._submit(p)

    def _submit(self, path: str) -> None:
        if not self._enabled or self._pool is None or path in self._futures:
            return
        if self.keep and os.path.isfile(self._blob(path)) and os.path.isfile(self._index(path)):
            return  # already cached from an earlier epoch
        self._futures[path] = self._pool.submit(
            self._extract, path, self._skip_samples.get(path, 0)
        )

    def set_skip(self, path: str, samples: int) -> None:
        """Declare that ``path``'s first ``samples`` samples are replay-skipped.

        Resume fast path (user report 2026-12-19: the mid-epoch resume skip
        re-reads and decodes the whole already-trained prefix — hours on full
        data): extraction then indexes the skipped head members with size 0
        and never copies their payload, so the resume phase costs one tar
        header scan per archive instead of a full data replay. ``samples``
        is consumed lazily by member_iter (sentinel yields), so the 38-per-
        npz planning estimate may overshoot into the next member — exact.
        """
        if samples > 0:
            self._skip_samples[path] = int(samples)

    def _warn(self, msg: str) -> None:
        if not self._warned:
            self._warned = True
            print(f"[npz-cache] WARNING: {msg}", flush=True)

    def _extract(self, path: str, skip_samples: int = 0) -> bool:
        """Stream one archive into blob+index files; True on success.

        ``skip_samples`` is accepted for API compatibility but NOT used —
        the replay-skip fast path is handled entirely by the dataset's
        ``_stream_budget`` (decode-and-discard), not by extraction-level
        skipping. Extraction always copies all payloads; the dataset
        skips the first ``_stream_budget`` samples in the decode loop.
        """
        import json
        import os
        import tarfile

        blob_p, idx_p = self._blob(path), self._index(path)
        if self.keep and os.path.isfile(idx_p) and os.path.isfile(blob_p):
            return True
        tmp_b, tmp_i = blob_p + ".partial", idx_p + ".partial"
        try:
            entries = []
            off = 0
            consumed = 0  # payload-copied members (the max_npz unit)
            with open(tmp_b, "wb") as fb:
                with tarfile.open(path, mode="r|gz") as tf:
                    for member in tf:
                        if not member.isfile() or not member.name.endswith(".npz"):
                            continue
                        fobj = tf.extractfile(member)
                        if fobj is None:
                            continue
                        # max_npz caps the *consumed* (payload) members.
                        if self.max_npz is not None and consumed >= self.max_npz:
                            break
                        data = fobj.read()  # one ~KB-MB npz at a time — bounded
                        fb.write(data)
                        entries.append([member.name, off, len(data), 0])
                        off += len(data)
                        consumed += 1
            os.replace(tmp_b, blob_p)
            with open(tmp_i, "w") as fi:
                json.dump(entries, fi)
            os.replace(tmp_i, idx_p)
            self._extracted.add(path)
            self._skip_samples.pop(path, None)
            return True
        except Exception as e:  # unreadable archive / disk full → fallback
            for p in (tmp_b, tmp_i):
                try:
                    os.remove(p)
                except OSError:
                    pass
            self._warn(f"extraction of {path} failed ({e}); falling back to streaming")
            self._skip_samples.pop(path, None)
            return False

    # -- consumption ---------------------------------------------------------

    def member_iter(self, path: str, max_npz: Optional[int] = None):
        """Yield ``(member, npz_bytes)`` via mmap when the blob is ready.

        Blocks until this archive's prefetch finishes (it was submitted at
        least ``window`` archives ago, so the wait is normally zero), then
        serves through ``mmap``. On any failure, falls back to the direct
        streaming reader — training never blocks on the cache.
        """
        import json
        import mmap
        import os

        if not self._enabled:
            yield from iter_npz_members(path, max_npz if max_npz is not None else self.max_npz)
            return

        # Lookahead: keep the pipeline ``window`` archives ahead of `path`.
        try:
            i = self._paths.index(path)
            for j in range(i + 1, min(len(self._paths), i + 1 + self.window)):
                self._submit(self._paths[j])
        except (ValueError, AttributeError):
            pass

        fut = self._futures.pop(path, None)
        ok = False
        if fut is not None:
            try:
                ok = fut.result()
            except Exception as e:
                self._warn(f"prefetch future failed for {path}: {e}")
        if not (ok and os.path.isfile(self._blob(path)) and os.path.isfile(self._index(path))):
            # Fallback streaming: the dataset's _stream_budget handles the
            # skip by decoding-and-discarding samples. No special handling
            # needed here — just stream the archive normally.
            yield from iter_npz_members(path, max_npz if max_npz is not None else self.max_npz)
            return

        limit = max_npz if max_npz is not None else self.max_npz
        with open(self._blob(path), "rb") as fb:
            size = fb.seek(0, os.SEEK_END)
            if size == 0:
                self._skip_samples.pop(path, None)
                return
            mm = mmap.mmap(fb.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                with open(self._index(path)) as fi:
                    entries = json.load(fi)
                count = 0
                for entry in entries:
                    name, off, size = entry[0], entry[1], entry[2]
                    yield name, mm[off : off + size]  # mmap slice
                    count += 1
                    if limit is not None and count >= limit:
                        break
                self._skip_samples.pop(path, None)
            finally:
                mm.close()

    def set_paths(self, paths) -> None:
        """Record the worker's archive order (used for lookahead submits)."""
        self._paths = list(paths)

    # -- teardown ------------------------------------------------------------

    def release(self, path: str) -> None:
        """用完释放: delete this archive's blob+index after full consumption."""
        import os

        if self.keep:
            return
        for p in (self._blob(path), self._index(path), self._blob(path) + ".partial"):
            try:
                os.remove(p)
            except OSError:
                pass
        self._futures.pop(path, None)

    def shutdown(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None
        self._futures.clear()
        if not self.keep:
            # Early-exit hygiene: drop any blob extracted but not yet consumed
            # so the on-disk window stays bounded (用完释放).
            for path in list(self._extracted):
                self.release(path)
            self._extracted.clear()
