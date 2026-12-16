"""LibPressio adapter (optional dependency).

Written against the LibPressio 1.0.x high-level Python module ``libpressio``
(``tools/swig/libpressio.py``): ``PressioCompressor(compressor_id,
early_config, compressor_config, name)``, ``encode``/``decode``,
``get_options`` (runtime options), ``get_compile_config`` (which holds the
``pressio:version*`` keys), and ``PressioMetrics(ids, early_config,
metrics_config, name)``. The unit tests exercise it against a fake module with
the same surface; tests against a real build are skipped when the bindings are
missing (they are not on PyPI; build them with Spack ``libpressio +python``).

Design rules this adapter follows:
- LibPressio's option dict is stored verbatim (``compressor_id``,
  ``early_config``, ``compressor_config``); we do not mirror options in pydantic.
- Unknown option keys are rejected by checking them against ``get_options()``.
- Error-bound keys (``pressio:abs``/``rel``/``pw_rel``) are not allowed in the
  config; the bound is an experiment axis and is set per call. A compressor
  that does not expose the requested bound key (fpzip and bit grooming take
  precision knobs instead) raises instead of silently ignoring the bound.
- Versions come from the ``pressio:version*`` keys of ``get_compile_config()``,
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
        self._c = self._lp.PressioCompressor(
            self._spec["compressor_id"], self._spec["early_config"], self._spec["compressor_config"], ""
        )
        self._option_keys = set(_flatten_keys(self._c.get_options()))
        self._check_options()

    def _check_options(self) -> None:
        unknown = [k for k in self._spec["compressor_config"] if k not in self._option_keys]
        if unknown:
            raise ValueError(f"{self._spec['compressor_id']}: unknown options {unknown}")

    def supports(self, eb_mode: str) -> bool:
        return f"pressio:{eb_mode}" in self._option_keys

    # -- Compressor protocol ---------------------------------------------
    def config(self) -> dict[str, Any]:
        return self._resolved

    def config_hash(self) -> str:
        return self._hash

    def versions(self) -> dict[str, Any]:
        compile_cfg = self._c.get_compile_config()
        vkeys: dict[str, Any] = {}
        _find_version_keys(compile_cfg, vkeys)
        return {
            "compressor_id": self._spec["compressor_id"],
            "pressio_versions": vkeys,
            "libpressio": libpressio_version(),
            "compile_config": compile_cfg,
            "libraries": loaded_libraries(),
        }

    def compress(self, x: np.ndarray, eb: ErrorBound) -> Encoded:
        key = f"pressio:{eb.mode}"
        if key not in self._option_keys:
            raise ValueError(
                f"{self._spec['compressor_id']} does not take {key}; it has no {eb.mode} error bound "
                "(precision-based compressors need their own option sweep)"
            )
        self._c.set_options({key: float(eb.value)})
        x = np.ascontiguousarray(x)
        payload = self._c.encode(x)
        return Encoded(payload=np.asarray(payload, dtype=np.uint8).tobytes(), shape=tuple(x.shape), dtype=x.dtype)

    def decompress(self, enc: Encoded) -> np.ndarray:
        out = np.empty(enc.shape, dtype=enc.dtype)
        comp = np.frombuffer(enc.payload, dtype=np.uint8)
        y = self._c.decode(comp, out)
        return np.asarray(y).reshape(enc.shape)


def _flatten_keys(d: Any, prefix: str = "") -> list[str]:
    if isinstance(d, Mapping):
        keys = []
        for k, v in d.items():
            keys.append(k)
            keys.extend(_flatten_keys(v))
        return keys
    return []


def libpressio_version() -> str | None:
    """LibPressio's own version, from the low-level SWIG module."""
    try:
        pressio = importlib.import_module("pressio")
        v = pressio.version()
        return v.decode() if isinstance(v, bytes) else str(v)
    except Exception:  # pragma: no cover - depends on the build
        return None


def pressio_metrics(x: np.ndarray, payload: bytes, y: np.ndarray, ids=("error_stat", "size")) -> dict[str, Any]:
    """Run LibPressio metrics on plain arrays (works for our PQE pipelines too)."""
    lp = _require()
    m = lp.PressioMetrics(list(ids), {}, {}, None)
    return dict(m.evaluate(np.ascontiguousarray(x), bytes(payload), np.ascontiguousarray(y)))
