"""Loop hooks that measure predictor/quantizer quality inside the closed loop."""

from __future__ import annotations

import numpy as np

from fpcbench.pqe.types import OUTLIER, StageContext


def entropy_bits(counts: np.ndarray) -> float:
    """Shannon entropy (bits/symbol) of a histogram."""
    counts = counts[counts > 0].astype(np.float64)
    if counts.size == 0:
        return 0.0
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


class PQStats:
    """Prediction-error and code statistics.

    Metrics (prefixed ``stage:``): number of points, outlier fraction, empirical
    code entropy, mean/RMS/max-abs prediction error (x - pred, closed loop), and
    max reconstruction error relative to the bound.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._n = 0
        self._outliers = 0
        self._code_counts: dict[int, int] = {}
        self._sum = 0.0
        self._sumsq = 0.0
        self._maxabs = 0.0
        self._max_err_ratio = 0.0
        self._eb = 0.0

    def on_start(self, ctx: StageContext) -> None:
        self.reset()
        self._eb = ctx.eb_abs

    def on_wave(self, wave, value, pred, bound, codes, recon) -> None:
        v = value.astype(np.float64)
        finite = np.isfinite(v) & np.isfinite(pred)
        e = (v - pred)[finite]
        self._n += codes.size
        self._outliers += int(np.count_nonzero(codes == OUTLIER))
        u, c = np.unique(codes, return_counts=True)
        for k, n in zip(u.tolist(), c.tolist()):
            self._code_counts[k] = self._code_counts.get(k, 0) + n
        if e.size:
            self._sum += float(e.sum())
            self._sumsq += float((e * e).sum())
            self._maxabs = max(self._maxabs, float(np.abs(e).max()))
        if self._eb > 0:
            r = recon.astype(np.float64)[finite] - v[finite]
            if r.size:
                self._max_err_ratio = max(self._max_err_ratio, float(np.abs(r).max()) / self._eb)

    def on_end(self) -> None:
        pass

    def metrics(self) -> dict[str, float]:
        n = max(self._n, 1)
        counts = np.fromiter(self._code_counts.values(), dtype=np.int64)
        return {
            "stage:points": float(self._n),
            "stage:outlier_fraction": self._outliers / n,
            "stage:code_entropy_bits": entropy_bits(counts),
            "stage:pred_error_mean": self._sum / n,
            "stage:pred_error_rms": float(np.sqrt(self._sumsq / n)),
            "stage:pred_error_max_abs": self._maxabs,
            "stage:max_error_over_bound": self._max_err_ratio,
        }
