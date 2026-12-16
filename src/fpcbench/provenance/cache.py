"""Run-level result cache: reuse a finished run instead of recomputing it.

Granularity is one *run* (field x compressor config x build x bound x repeat),
the same unit the store already keys on. A run is reused only if its
**result key** matches a run that was actually computed earlier:

- what is computed: field content hash, resolved compressor config hash, run
  scope, bound mode/value, repeat, target-search settings, stage statistics on/off;
- what computes it: the build id (compressor version, LibPressio version and
  compile config, loaded library hashes, NumPy/zstd/libbsc versions for PQE),
  Python version, machine architecture, Spack lock hash, and thread-count
  environment variables (OpenMP compressors may split work by thread count);
- the **code fingerprint**: SHA-256 over the source files of fpcbench that the
  run can depend on (see :func:`code_fingerprint`), not the git commit, so a
  pull that only touches docs, experiment files, scripts, tests, the report or
  an unrelated compressor family does not invalidate results.

Timings additionally depend on the machine and on how the experiment is
executed. The **timing key** (host, CPU, kernel, memory, worker count, threads
per worker, pinning, timing iterations, warm-up) decides whether timings may be
reused too. In ``full`` mode (default) a run whose timing key differs is
recomputed; in ``results`` mode it is reused without timings.

Reused runs are full rows of the new experiment (so reports work unchanged),
with a ``run_cache`` row pointing to the run that computed them.
"""

from __future__ import annotations

import inspect
import os
import platform
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Literal

import numpy as np

import fpcbench
from fpcbench.hashing import canonical_json, config_hash, sha256_file

CacheMode = Literal["full", "results", "off"]
CACHE_MODES = ("full", "results", "off")

#: Statuses whose results are deterministic outcomes worth reusing (errors are retried).
CACHEABLE_STATUS = ("ok", "bound_violated", "target_missed")

#: Bump when the meaning of a cache key changes, so old keys can never match.
KEY_VERSION = 1

#: Modules that cannot change a run's results: they only read the store, parse
#: the command line, or map catalog references to files (whose content is
#: hashed as the field). Everything else in the package counts.
RESULT_NEUTRAL = frozenset({"report.py", "cli.py", "catalog.py", "provenance/cache.py"})

#: Parts of the package used only by one compressor family.
FAMILY_DIRS = {"pqe": ("pqe/", "backends/libbsc.py"), "pressio": ("backends/pressio.py",)}

THREAD_ENV_VARS = ("OMP_NUM_THREADS", "OMP_PROC_BIND", "OMP_PLACES", "MKL_NUM_THREADS",
                   "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")


def _package_root() -> Path:
    return Path(fpcbench.__file__).resolve().parent


@lru_cache(maxsize=None)
def _package_files(root: Path) -> tuple[tuple[str, str], ...]:
    """(relative path, sha256) of every source file of the package. Hashes the
    files on disk, so uncommitted edits (``--allow-dirty``) count too."""
    out = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix in (".py", ".sql") and "__pycache__" not in p.parts:
            out.append((p.relative_to(root).as_posix(), sha256_file(p)))
    return tuple(out)


def _family(cfg: dict[str, Any]) -> str | None:
    comp = cfg.get("component")
    return {"pqe_pipeline": "pqe", "pressio": "pressio"}.get(comp)


def _component_objects(compressor: Any) -> Iterable[Any]:
    loop = getattr(compressor, "loop", None)
    if loop is not None:
        yield from (loop.predictor, loop.quantizer, loop.traversal, loop.bound_policy, loop.state_codec)
    yield from getattr(compressor, "transforms", ())
    for attr in ("coder", "lossless"):
        if hasattr(compressor, attr):
            yield getattr(compressor, attr)


def code_fingerprint(compressor: Any, root: Path | None = None) -> dict[str, Any] | None:
    """Source files a run of ``compressor`` depends on, as ``{"scope", "files"}``.

    - core: every package file except :data:`RESULT_NEUTRAL` and the
      compressor-family files in :data:`FAMILY_DIRS`;
    - plus the files of the compressor's own family (PQE or LibPressio);
    - plus the source file of every PQE component class defined outside fpcbench
      (custom components registered by the user).

    Unknown compressor kinds depend on the whole package (conservative). Returns
    ``None`` (do not cache) if a component's source cannot be located.
    """
    root = root or _package_root()
    family = _family(compressor.config())
    all_family = tuple(x for v in FAMILY_DIRS.values() for x in v)

    def wanted(rel: str) -> bool:
        if family is None:
            return True
        if rel in RESULT_NEUTRAL:
            return False
        if rel.startswith(all_family):
            return rel.startswith(FAMILY_DIRS[family])
        return True

    files = {rel: h for rel, h in _package_files(root) if wanted(rel)}
    for obj in _component_objects(compressor):
        modname = type(obj).__module__
        if modname.split(".")[0] == "fpcbench":
            continue
        try:
            src = inspect.getsourcefile(type(obj)) if modname in sys.modules else None
        except TypeError:
            src = None
        if not src or not os.path.isfile(src):
            return None
        files[f"external:{modname}"] = sha256_file(src)
    return {"scope": family or "package", "files": files}


@dataclass(frozen=True)
class CacheContext:
    """Per-experiment key material that does not depend on the run."""

    mode: CacheMode
    result_env: dict[str, Any]
    timing_env: dict[str, Any]


def make_context(mode: CacheMode, env: Any, execution: Any, timing_iterations: int,
                 warmup: bool) -> CacheContext:
    result_env = {
        "python": sys.version,
        "python_implementation": platform.python_implementation(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "spack_lock_sha256": env.spack_lock_sha256,
        "thread_env": {k: os.environ[k] for k in THREAD_ENV_VARS if k in os.environ},
    }
    timing_env = {
        "hostname": env.hostname, "os": env.os, "kernel": env.kernel, "cpu_model": env.cpu_model,
        "cpu_flags": env.cpu_flags, "n_cores": env.n_cores, "mem_bytes": env.mem_bytes, "gpu": env.gpu,
        "affinity": env.details.get("affinity"),
        "workers": execution.workers, "threads_per_worker": execution.threads_per_worker,
        "pin": execution.pin, "timing_iterations": timing_iterations, "warmup": warmup,
    }
    return CacheContext(mode, result_env, timing_env)


def result_key(*, ctx: CacheContext, code_fp: str, field_sha256: str, config_hash_: str, build_id: str,
               scope: str, stage_pos: int, eb_mode: str, eb_value: float, repeat: int,
               target: dict[str, Any] | None, stage_stats: bool) -> dict[str, Any]:
    return {
        "key_version": KEY_VERSION, "kind": "result", "code_fingerprint": code_fp,
        "field_sha256": field_sha256, "config_hash": config_hash_, "build_id": build_id,
        "scope": scope, "stage_pos": stage_pos, "eb_mode": eb_mode, "eb_value": float(eb_value),
        "repeat": repeat, "target": target, "stage_stats": stage_stats, "env": ctx.result_env,
    }


def timing_key(ctx: CacheContext, rkey_hash: str) -> dict[str, Any]:
    return {"key_version": KEY_VERSION, "kind": "timing", "result_key": rkey_hash, "env": ctx.timing_env}


def key_hash(key: dict[str, Any]) -> str:
    return config_hash(key)


__all__ = [
    "CACHEABLE_STATUS", "CACHE_MODES", "CacheContext", "CacheMode", "canonical_json", "code_fingerprint",
    "key_hash", "make_context", "result_key", "timing_key",
]
