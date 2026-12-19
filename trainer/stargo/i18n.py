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

"""Terminal-output language switching for the STARGO training scripts.

The repository is English-first (it is published for other readers); this
module lets a user run the training scripts with Chinese terminal output:

    python train_stargo.py --lang zh ...        # explicit flag
    STARGO_LANG=zh bash train_gpu.sh resume     # environment variable
    python train_modules.py                     # guided mode asks at startup

Only human-readable status messages go through :func:`T`; numeric progress
lines (losses, lr, grad-norm, samples/s, VRAM) are language-neutral and are
never wrapped. The default language is English, so existing behaviour and the
test-suite assertions on error-message content are unchanged.
"""

from __future__ import annotations

import os

_LANG = "zh" if os.environ.get("STARGO_LANG", "").lower().startswith("zh") else "en"


def set_lang(lang: str | None) -> None:
    """Set the output language: 'zh' (or 'zh_CN', ...) -> Chinese, else English."""
    global _LANG
    _LANG = "zh" if (lang or "").lower().startswith("zh") else "en"


def get_lang() -> str:
    """Current output language code ('en' or 'zh')."""
    return _LANG


def is_zh() -> bool:
    return _LANG == "zh"


def T(en: str, zh: str) -> str:
    """Return the Chinese variant of a user-facing message when zh is active."""
    return zh if _LANG == "zh" else en