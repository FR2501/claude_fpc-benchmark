"""Input loading. Version 1: raw binary (SDRBench style) and synthetic fields."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, model_validator


class DatasetSpec(BaseModel):
    """One input field.

    Raw binary: ``{name, path, dtype, shape}`` (C order, little-endian unless
    ``byteorder: big``). Synthetic: ``{name, synthetic: smooth|noise|step, shape, seed}``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    dataset: str | None = None
    path: str | None = None
    dtype: Literal["float32", "float64"] = "float32"
    shape: tuple[int, ...]
    byteorder: Literal["little", "big"] = "little"
    origin_url: str | None = None
    synthetic: Literal["smooth", "noise", "step"] | None = None
    seed: int = 0

    @model_validator(mode="after")
    def _one_source(self) -> "DatasetSpec":
        if (self.path is None) == (self.synthetic is None):
            raise ValueError("give exactly one of path or synthetic")
        return self

    @property
    def locator(self) -> str:
        return "raw" if self.path else f"synthetic:{self.synthetic}:seed={self.seed}"


def load(spec: DatasetSpec) -> np.ndarray:
    if spec.path is not None:
        dt = np.dtype(spec.dtype).newbyteorder("<" if spec.byteorder == "little" else ">")
        x = np.fromfile(Path(spec.path), dtype=dt)
        n = int(np.prod(spec.shape))
        if x.size != n:
            raise ValueError(f"{spec.path}: {x.size} values, shape {spec.shape} needs {n}")
        return x.reshape(spec.shape).astype(np.dtype(spec.dtype))
    return synthetic(spec.synthetic, spec.shape, spec.seed, np.dtype(spec.dtype))  # type: ignore[arg-type]


def synthetic(kind: str, shape: tuple[int, ...], seed: int = 0, dtype=np.float32) -> np.ndarray:
    """Deterministic test fields: smooth (integrated noise), noise (white), step (piecewise constant + noise)."""
    rng = np.random.default_rng(seed)
    if kind == "noise":
        x = rng.standard_normal(shape)
    elif kind == "smooth":
        x = rng.standard_normal(shape)
        for ax in range(len(shape)):
            x = np.cumsum(x, axis=ax)
        x /= np.abs(x).max() or 1.0
    elif kind == "step":
        grids = np.meshgrid(*[np.linspace(0, 1, n) for n in shape], indexing="ij")
        x = np.floor(4 * sum(grids)) + 0.01 * rng.standard_normal(shape)
    else:
        raise ValueError(f"unknown synthetic field {kind!r}")
    return x.astype(dtype)
