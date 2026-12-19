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

"""GPU telemetry via the NVIDIA driver's own NVML management API.

User directive (2026-12-19): GPU data acquisition should use driver-provided
methods as far as possible. NVML (``libnvidia-ml.so.1`` on Linux, ``nvml.dll``
on Windows) ships with the NVIDIA driver — on the development machine driver
615.71.10 (RTX 5090 D v2, CUDA UMD 13.4) — and is the driver's official
interface for device memory, driver version and running compute processes.

This module binds it directly through ``ctypes``: zero new pip dependencies
(no wheel-compatibility concerns on the free-threaded Python 3.15 stack).
Query order: NVML first; an ``nvidia-smi`` subprocess is only a last-resort
fallback; if neither works the queries return ``None``/empty and callers
degrade gracefully.

The training loop's allocator stats (``torch.cuda.memory_allocated`` /
``mem_get_info`` in ``trainer.py``) stay on torch — those are CUDA driver
calls as well, and they report process-internal state NVML cannot see.

CLI (runs standalone — invoke by file path from shell scripts so the package
``__init__`` (which imports torch) is never triggered):

    python stargo/gpu.py --report     # one-line summary of driver-reported state
    python stargo/gpu.py --free-mb    # integer free MiB (NVML, else nvidia-smi)
"""

from __future__ import annotations

import ctypes
import subprocess
import sys

# ---------------------------------------------------------------------------
# NVML structures and library binding (ctypes)
# ---------------------------------------------------------------------------


class _Memory(ctypes.Structure):
    """``nvmlMemory_t`` — all sizes in bytes."""

    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _ProcessInfo(ctypes.Structure):
    """``nvmlProcessInfo_v3_t`` — only pid + usedGpuMemory are consumed."""

    _fields_ = [
        ("pid", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
        ("gpuInstanceId", ctypes.c_uint),
        ("computeInstanceId", ctypes.c_uint),
    ]


_LIB = None
_LOAD_TRIED = False


def _load_lib():
    """dlopen the driver's NVML library once; None when absent."""
    global _LIB, _LOAD_TRIED
    if _LOAD_TRIED:
        return _LIB
    _LOAD_TRIED = True
    names = ["libnvidia-ml.so.1", "libnvidia-ml.so"]
    if sys.platform == "win32":
        names = ["nvml.dll"]
    for name in names:
        try:
            _LIB = ctypes.CDLL(name)
            return _LIB
        except OSError:
            continue
    return None


def _nvml():
    """Initialised NVML handle, or None when the driver library is unusable."""
    lib = _load_lib()
    if lib is None:
        return None
    if not getattr(lib, "_stargo_inited", False):
        init = getattr(lib, "nvmlInit_v2", None) or lib.nvmlInit
        try:
            if init() != 0:
                return None
        except OSError:
            return None
        lib._stargo_inited = True
    return lib


def _device(lib, index: int = 0):
    h = ctypes.c_void_p()
    get = getattr(lib, "nvmlDeviceGetHandleByIndex_v2", None) or getattr(
        lib, "nvmlDeviceGetHandleByIndex", None
    )
    if get is None or get(index, ctypes.byref(h)) != 0:
        return None
    return h


# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------


def driver_version() -> str | None:
    """NVIDIA driver version string (e.g. '615.71.10'), or None."""
    lib = _nvml()
    if lib is None:
        return None
    buf = ctypes.create_string_buffer(96)
    if lib.nvmlSystemGetDriverVersion(buf, 96) != 0:
        return None
    return buf.value.decode("utf-8", "replace")


def gpu_name(index: int = 0) -> str | None:
    """Device product name, or None."""
    lib = _nvml()
    if lib is None:
        return None
    h = _device(lib, index)
    if h is None:
        return None
    buf = ctypes.create_string_buffer(128)
    fn = lib.nvmlDeviceGetName
    # Dual ABI across driver generations: older (e.g. 615.71.10) returns an
    # int status and fills the buffer; newer may return the char* directly
    # (which an int restype would truncate to a nonzero value). Try the
    # status ABI first, then reinterpret the return as a pointer.
    try:
        fn.restype = ctypes.c_int
        rc = fn(h, buf, 128)
        if rc == 0 and buf.value:
            return buf.value.decode("utf-8", "replace")
        fn.restype = ctypes.c_char_p
        r = fn(h, buf, 128)
    except OSError:
        return None
    finally:
        fn.restype = ctypes.c_int
    if isinstance(r, bytes) and r:
        return r.decode("utf-8", "replace")
    return None


def memory_info(index: int = 0):
    """``(total_bytes, used_bytes, free_bytes)`` via NVML, or None."""
    lib = _nvml()
    if lib is None:
        return None
    h = _device(lib, index)
    if h is None:
        return None
    mem = _Memory()
    if lib.nvmlDeviceGetMemoryInfo(h, ctypes.byref(mem)) != 0:
        return None
    return mem.total, mem.used, mem.free


def compute_processes(index: int = 0, max_procs: int = 256):
    """Best-effort ``[(pid, used_gpu_memory_bytes)]`` of compute clients."""
    lib = _nvml()
    if lib is None:
        return []
    h = _device(lib, index)
    if h is None:
        return []
    count = ctypes.c_uint(max_procs)
    infos = (_ProcessInfo * max_procs)()
    fn = (
        getattr(lib, "nvmlDeviceGetComputeRunningProcesses_v3", None)
        or getattr(lib, "nvmlDeviceGetComputeRunningProcesses_v2", None)
        or getattr(lib, "nvmlDeviceGetComputeRunningProcesses", None)
    )
    if fn is None:
        return []
    try:
        if fn(h, ctypes.byref(count), infos) != 0:
            return []
    except OSError:
        return []
    return [(infos[i].pid, infos[i].usedGpuMemory) for i in range(count.value)]


def free_mb(index: int = 0) -> int | None:
    """Device free VRAM in MiB (NVML first, nvidia-smi fallback), else None."""
    mi = memory_info(index)
    if mi is not None:
        return round(mi[2] / 2**20)
    fb = _smi_query()
    return fb[0] if fb else None


# ---------------------------------------------------------------------------
# Last-resort nvidia-smi fallback (only when the NVML library is unusable)
# ---------------------------------------------------------------------------


def _smi_query():
    """``(free_mb, total_mb)`` from nvidia-smi, or None."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if out.returncode == 0 and out.stdout.strip():
            free_s, total_s = out.stdout.strip().splitlines()[0].split(",")
            return int(free_s.strip()), int(total_s.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return None


def _proc_name(pid: int) -> str:
    try:
        with open(f"/proc/{pid}/comm") as f:
            return f.read().strip()
    except OSError:
        return "?"


def describe(index: int = 0) -> str:
    """One-line summary of the driver-reported GPU state (pre-flight banner)."""
    mi = memory_info(index)
    if mi is None:
        fb = _smi_query()
        if fb is None:
            return "GPU info unavailable (no NVML library, no nvidia-smi)"
        return f"[nvidia-smi fallback] free={fb[0]}MiB total={fb[1]}MiB"
    total, used, free = mi
    parts = [
        f"[NVML driver={driver_version() or '?'}]",
        f"gpu='{gpu_name(index) or '?'}'",
        f"total={total / 2**20:.0f}MiB",
        f"used={used / 2**20:.0f}MiB",
        f"free={free / 2**20:.0f}MiB",
    ]
    procs = compute_processes(index)
    if procs:
        desc = ", ".join(
            f"pid={p} {_proc_name(p)} {m / 2**30:.1f}GB" for p, m in procs
        )
        parts.append(f"| compute procs: {desc}")
    return " ".join(parts)


def main(argv) -> int:
    if "--free-mb" in argv:
        v = free_mb()
        print(v if v is not None else "")
        return 0 if v is not None else 1
    print(describe())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))