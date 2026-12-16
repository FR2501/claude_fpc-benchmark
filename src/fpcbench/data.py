"""Input loading: raw binary (SDRBench style), catalog references, synthetic fields."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, model_validator


class DatasetSpec(BaseModel):
    """One input field.

    Raw binary: ``{name, path, dtype, shape}`` (C order, little-endian unless
    ``byteorder: big``). Catalog: ``{ref: "sdrbench:Hurricane-ISABEL/Pf48"}``
    fills in path, dtype, shape, dataset and origin URL from the manifest, and
    the runner verifies the file against the recorded checksum. Synthetic:
    ``{name, synthetic: smooth|noise|step, shape, seed}``.

    ``subset: [[start, stop], ...]`` (one pair per dimension, C order) crops the
    field after loading; it is part of the locator, so the cropped array is a
    distinct field in the store (its own content hash) linked to the same file.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str | None = None
    ref: str | None = None
    dataset: str | None = None
    path: str | None = None
    dtype: Literal["float32", "float64"] = "float32"
    shape: tuple[int, ...] | None = None
    subset: tuple[tuple[int, int], ...] | None = None
    byteorder: Literal["little", "big"] = "little"
    origin_url: str | None = None
    synthetic: Literal["smooth", "noise", "step"] | None = None
    seed: int = 0

    @model_validator(mode="before")
    @classmethod
    def _resolve_ref(cls, data):
        if isinstance(data, dict) and data.get("ref"):
            from fpcbench.catalog import resolve_ref

            e, path, _ = resolve_ref(data["ref"])
            clash = {"path", "dtype", "shape", "synthetic"} & set(data)
            if clash:
                raise ValueError(f"{data['ref']}: {sorted(clash)} come from the catalog, do not set them")
            data = {
                "name": e.name, "dataset": e.dataset, "origin_url": e.archive_url,
                **data, "path": str(path), "dtype": e.dtype, "shape": e.shape,
            }
        return data

    @model_validator(mode="after")
    def _one_source(self) -> "DatasetSpec":
        if (self.path is None) == (self.synthetic is None):
            raise ValueError("give exactly one of path, ref or synthetic")
        if self.shape is None:
            raise ValueError("shape is required")
        if self.name is None:
            raise ValueError("name is required")
        if self.subset is not None:
            if len(self.subset) != len(self.shape):
                raise ValueError(f"subset needs one [start, stop] per dimension of {self.shape}")
            for (a, b), n in zip(self.subset, self.shape):
                if not (0 <= a < b <= n):
                    raise ValueError(f"subset {list(self.subset)} out of range for shape {self.shape}")
        return self

    @property
    def expected_sha256(self) -> str | None:
        """Recorded checksum of the source file, for catalog references."""
        if not self.ref:
            return None
        from fpcbench.catalog import resolve_ref

        return resolve_ref(self.ref)[2]

    @property
    def locator(self) -> str:
        base = ("ref:" + self.ref if self.ref else "raw") if self.path else f"synthetic:{self.synthetic}:seed={self.seed}"
        if self.subset is not None:
            base += ":subset=" + ",".join(f"{a}:{b}" for a, b in self.subset)
        return base


def load(spec: DatasetSpec) -> np.ndarray:
    if spec.path is not None:
        dt = np.dtype(spec.dtype).newbyteorder("<" if spec.byteorder == "little" else ">")
        x = np.fromfile(Path(spec.path), dtype=dt)
        n = int(np.prod(spec.shape))
        if x.size != n:
            raise ValueError(f"{spec.path}: {x.size} values, shape {spec.shape} needs {n}")
        x = x.reshape(spec.shape).astype(np.dtype(spec.dtype))
    else:
        x = synthetic(spec.synthetic, spec.shape, spec.seed, np.dtype(spec.dtype))  # type: ignore[arg-type]
    if spec.subset is not None:
        x = np.ascontiguousarray(x[tuple(slice(a, b) for a, b in spec.subset)])
    return x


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
