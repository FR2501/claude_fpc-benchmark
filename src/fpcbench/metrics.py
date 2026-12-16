"""Error and size metrics in NumPy.

These cover what every run needs without LibPressio. When LibPressio is
installed, its metrics (``error_stat``, ``ssim``, ...) can be added through
:func:`fpcbench.backends.pressio.pressio_metrics`, for our pipelines and
external compressors alike.
"""

from __future__ import annotations

import math

import numpy as np

from fpcbench.errorbound import ErrorBound


def error_metrics(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    x64 = x.astype(np.float64)
    y64 = y.astype(np.float64)
    finite = np.isfinite(x64)
    d = (y64 - x64)[finite]
    xf = x64[finite]
    vr = float(xf.max() - xf.min()) if xf.size else 0.0
    mse = float(np.mean(d * d)) if d.size else 0.0
    rmse = math.sqrt(mse)
    out = {
        "error:max_abs": float(np.abs(d).max()) if d.size else 0.0,
        "error:mean": float(d.mean()) if d.size else 0.0,
        "error:rmse": rmse,
        "error:value_range": vr,
        "error:nrmse": rmse / vr if vr > 0 else 0.0,
        "error:psnr": 20 * math.log10(vr) - 10 * math.log10(mse) if mse > 0 and vr > 0 else math.inf,
        "error:nonfinite_mismatch": float(
            np.count_nonzero(~finite & ~((x64 == y64) | (np.isnan(x64) & np.isnan(y64))))
        ),
    }
    if d.size > 1 and np.std(d) > 0:
        out["error:lag1_autocorr"] = float(np.corrcoef(d[:-1], d[1:])[0, 1])
    return out


def size_metrics(x: np.ndarray, compressed_bytes: int) -> dict[str, float]:
    return {
        "size:compressed_bytes": float(compressed_bytes),
        "size:compression_ratio": x.nbytes / compressed_bytes if compressed_bytes else math.inf,
        "size:bit_rate": 8.0 * compressed_bytes / x.size if x.size else 0.0,
    }


def bound_violations(x: np.ndarray, y: np.ndarray, eb: ErrorBound, eb_abs: float) -> int:
    """Number of points violating the requested bound (non-finite values must round-trip exactly)."""
    x64 = x.astype(np.float64)
    y64 = y.astype(np.float64)
    finite = np.isfinite(x64)
    err = np.abs(y64 - x64)
    if eb.mode == "pw_rel":
        tol = eb.value * np.abs(x64)
    else:
        tol = eb_abs
    bad = finite & ~(err <= tol)
    same = (x64 == y64) | (np.isnan(x64) & np.isnan(y64))
    bad |= ~finite & ~same
    return int(np.count_nonzero(bad))


#: compression ratio at or below which a lossless reconstruction is treated as "stored raw"
PASSTHROUGH_MAX_CR = 1.05


def passthrough_suspect(compression_ratio: float | None, max_abs_error: float | None, eb_abs: float | None) -> bool:
    """True if a lossy run looks like the compressor stored the input instead of compressing it.

    A bit-exact reconstruction (max error 0) under a non-zero bound together with a compression
    ratio of about 1 is what MGARD-X does when its output would exceed the input: it copies the
    raw data (``CR < 1.0 -> "Using uncompressed data instead"``). Such a run is valid in the
    sense of the bound, but it is not a rate-distortion point of the lossy method.
    """
    if compression_ratio is None or max_abs_error is None or not eb_abs:
        return False
    return max_abs_error == 0 and compression_ratio <= PASSTHROUGH_MAX_CR
