"""LibPressio adapter (optional dependency).

STATUS: stub. Written against the LibPressio 1.0.x Python API (``libpressio``
module: ``PressioCompressor.from_config``, ``encode``/``decode``,
``get_options``, ``get_config``, ``get_compile_config``) but NOT yet exercised
against a real build: the bindings are not on PyPI and must be built via Spack
(``libpressio +python``). Tests that need it are skipped when it is missing.

Design rules this adapter follows:
- LibPressio's option dict is stored verbatim (``compressor_id``,
  ``early_config``, ``compressor_config``); we do not mirror options in pydantic.
- Unknown option keys are rejected by checking them against ``get_options()``.
- Error-bound keys (``pressio:abs``/``rel``/``pw_rel``) are not allowed in the
  config; the bound is an experiment axis and is set per call.
- Versions come from the ``pressio:version*`` keys and ``get_compile_config()``,
  plus SHA-256 hashes of the loaded LibPressio shared libraries.
"""

from __future__ import annotations

import importlib
from typing import Any, Mapping

import numpy as np

from fpcbench.compressor import Encoded
from fpcbench.errorbound import ErrorBound
from fpcbench.hashing import config_hash, sha256_file

_BOUND_KEYS = {"pressio:abs", "pressio:rel", "pressio:pw_rel"}
_SCHEMA_VERSION = 1


def available() -> bool:
    try:
        importlib.import_module("libpressio")
    except ImportError:
        return False
    return True


def _require():
    try:
        return importlib.import_module("libpressio")
    except ImportError as e:  # pragma: no cover - depends on environment
        raise ImportError(
            "LibPressio Python bindings not found. They are not on PyPI; build them with Spack, "
            "e.g. `spack add libpressio@1.0.6 +python +sz3 +zfp` from robertu94/spack_packages, "
            "then `pip install -e .` into that environment's Python."
        ) from e


def supported_compressors() -> list[str]:
    return list(_require().supported_compressors())


def loaded_libraries(patterns: tuple[str, ...] = ("pressio",)) -> dict[str, str]:
    """``{path: sha256}`` of shared objects mapped into this process whose path
    contains one of ``patterns`` (Linux, via /proc/self/maps)."""
    paths: set[str] = set()
    try:
        with open("/proc/self/maps") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 6 and ".so" in parts[5] and any(p in parts[5] for p in patterns):
                    paths.add(parts[5])
    except OSError:  # pragma: no cover - non-Linux
        return {}
    return {p: sha256_file(p) for p in sorted(paths)}


def _find_version_keys(cfg: Any, out: dict[str, Any]) -> None:
    if isinstance(cfg, Mapping):
        for k, v in cfg.items():
            if isinstance(k, str) and ":version" in k and not isinstance(v, Mapping):
                out[k] = v
            else:
                _find_version_keys(v, out)


def resolve_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a LibPressio spec and return its resolved config (no LibPressio needed)."""
    spec = dict(spec)
    unknown = set(spec) - {"compressor_id", "early_config", "compressor_config"}
    if unknown:
        raise ValueError(f"unknown keys in pressio spec: {sorted(unknown)}")
    if "compressor_id" not in spec:
        raise ValueError("pressio spec needs compressor_id")
    out = {
        "component": "pressio",
        "schema_version": _SCHEMA_VERSION,
        "compressor_id": spec["compressor_id"],
        "early_config": dict(spec.get("early_config", {})),
        "compressor_config": dict(spec.get("compressor_config", {})),
    }
    bad = _BOUND_KEYS & (set(out["early_config"]) | set(out["compressor_config"]))
    if bad:
        raise ValueError(f"error bound keys {sorted(bad)} belong to the experiment, not the config")
    return out


class PressioCompressor:
    """Any LibPressio compressor behind the :class:`fpcbench.Compressor` interface."""

    def __init__(self, spec: Mapping[str, Any], name: str | None = None):
        self._resolved = resolve_spec(spec)
        self._spec = {k: self._resolved[k] for k in ("compressor_id", "early_config", "compressor_config")}
        self.name = name or f"pressio:{self._spec['compressor_id']}"
        self._hash = config_hash(self._resolved)
        self._lp = _require()
        self._c = self._lp.PressioCompressor.from_config(self._spec)
        self._check_options()

    def _check_options(self) -> None:
        opts = self._c.get_options()
        known = set(_flatten_keys(opts))
        unknown = [k for k in self._spec["compressor_config"] if k not in known]
        if unknown:
            raise ValueError(f"{self._spec['compressor_id']}: unknown options {unknown}")

    # -- Compressor protocol ---------------------------------------------
    def config(self) -> dict[str, Any]:
        return self._resolved

    def config_hash(self) -> str:
        return self._hash

    def versions(self) -> dict[str, Any]:
        cfg = self._c.get_config()
        vkeys: dict[str, Any] = {}
        _find_version_keys(cfg, vkeys)
        return {
            "compressor_id": self._spec["compressor_id"],
            "pressio_versions": vkeys,
            "libpressio": getattr(self._lp, "__version__", None),
            "compile_config": self._c.get_compile_config(),
            "libraries": loaded_libraries(),
        }

    def compress(self, x: np.ndarray, eb: ErrorBound) -> Encoded:
        self._c.set_options({f"pressio:{eb.mode}": float(eb.value)})
        payload = self._c.encode(np.ascontiguousarray(x))
        return Encoded(payload=bytes(payload), shape=tuple(x.shape), dtype=x.dtype)

    def decompress(self, enc: Encoded) -> np.ndarray:
        out = np.empty(enc.shape, dtype=enc.dtype)
        comp = np.frombuffer(enc.payload, dtype=np.uint8)
        return self._c.decode(comp, out)


def _flatten_keys(d: Any, prefix: str = "") -> list[str]:
    if isinstance(d, Mapping):
        keys = []
        for k, v in d.items():
            keys.append(k)
            keys.extend(_flatten_keys(v))
        return keys
    return []


def pressio_metrics(x: np.ndarray, payload: bytes, y: np.ndarray, ids=("error_stat", "size")) -> dict[str, Any]:
    """Run LibPressio metrics on plain arrays (works for our PQE pipelines too)."""
    lp = _require()
    m = lp.PressioMetrics(list(ids))
    return dict(m.evaluate(x, np.frombuffer(payload, dtype=np.uint8), y))
