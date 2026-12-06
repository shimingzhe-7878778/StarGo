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
