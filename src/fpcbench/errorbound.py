"""Error bounds. The bound is an experiment axis, never part of a compressor config."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

BoundMode = Literal["abs", "rel", "pw_rel"]


@dataclass(frozen=True)
class ErrorBound:
    """A requested error bound.

    ``rel`` is relative to the value range (max - min) of the field, matching
    LibPressio's ``pressio:rel``. ``pw_rel`` is point-wise relative.
    """

    mode: BoundMode
    value: float

    def __post_init__(self) -> None:
        if self.mode not in ("abs", "rel", "pw_rel"):
            raise ValueError(f"unknown error bound mode {self.mode!r}")
        if not (self.value >= 0.0):  # also rejects NaN
            raise ValueError(f"error bound must be >= 0, got {self.value!r}")

    def to_abs(self, x: np.ndarray | None = None, *, value_range: float | None = None) -> float:
        """Convert to an absolute bound.

        Pass either the field ``x`` or its precomputed ``value_range``.
        ``pw_rel`` has no single absolute equivalent and raises.
        """
        if self.mode == "abs":
            return float(self.value)
        if self.mode == "rel":
            if value_range is None:
                if x is None:
                    raise ValueError("rel bound needs the field or its value range")
                value_range = field_value_range(x)
            return float(self.value) * float(value_range)
        raise NotImplementedError("pw_rel cannot be converted to a single absolute bound")


def field_value_range(x: np.ndarray) -> float:
    """max - min over finite values, computed in float64."""
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        return 0.0
    return float(np.max(finite).astype(np.float64) - np.min(finite).astype(np.float64))
