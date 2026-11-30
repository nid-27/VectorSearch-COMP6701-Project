"""Helpers shared by the experiment scripts: environment record and repeated timing."""

from __future__ import annotations

import datetime as _dt
import os
import platform
import statistics
import sys
import time
from typing import Callable

import numpy as np
import scipy


def cpu_model() -> str:
    """Human-readable CPU name (Windows registry / Linux /proc/cpuinfo / macOS sysctl)."""
    try:
        if sys.platform == "win32":
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        if sys.platform == "darwin":
            import subprocess
            return subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:  # best effort only; never fail an experiment over this
        pass
    return platform.processor() or "unknown"


def blas_info() -> str:
    """Name of the BLAS library NumPy is linked against (best effort)."""
    try:
        cfg = np.show_config(mode="dicts")
        blas = cfg["Build Dependencies"]["blas"]
        return f"{blas.get('name', '?')} {blas.get('version', '')}".strip()
    except Exception:
        return "unknown"


def environment() -> dict:
    """Everything needed to say on what the numbers were produced."""
    threads = {v: os.environ.get(v, "unset") for v in
               ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    return {
        "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "cpu": cpu_model(),
        "logical_cores": os.cpu_count(),
        "blas": blas_info(),
        "blas_thread_env": threads,
    }


def time_repeats(fn: Callable[[], object], repeats: int, warmup: int = 1) -> list[float]:
    """Run ``fn`` ``warmup`` times untimed, then ``repeats`` times; return seconds per run."""
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
    return out


def summarize(times: list[float]) -> dict:
    """Median and spread (IQR, min, max) of a list of timings in seconds."""
    q = np.percentile(times, [25, 50, 75])
    return {
        "median_s": float(q[1]),
        "q25_s": float(q[0]),
        "q75_s": float(q[2]),
        "min_s": float(min(times)),
        "max_s": float(max(times)),
        "stdev_s": float(statistics.stdev(times)) if len(times) > 1 else 0.0,
    }
