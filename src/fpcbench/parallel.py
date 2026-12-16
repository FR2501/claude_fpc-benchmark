"""Process-level parallelism for the experiment runner.

Independent runs (field x compressor x bound x repeat) go to a pool of worker
processes. Only the parent touches the SQLite store: workers return finished
rows, the parent writes them, so there is a single writer and no locking.

Timing under parallel load is not the same as timing on an idle machine
(shared memory bandwidth, L3, turbo clocks). Every run therefore records how it
was executed, as ``exec:*`` metrics:

- ``exec:workers``: worker processes running concurrently (1 = serial,
  in-process, exactly the pre-parallel code path),
- ``exec:threads_per_worker``: thread cap set for OpenMP/BLAS/numba in the
  workers (0 = not set, the library default),
- ``exec:cpu``: logical CPU the worker was pinned to (-1 = not pinned).

For timing-critical experiments use ``--jobs 1`` (or ``max_workers: 1`` in the
experiment YAML); results (sizes, hashes, errors) do not depend on the mode.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

#: Thread-count variables set in workers when ``threads_per_worker`` is given.
THREAD_ENV_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")


@dataclass(frozen=True)
class Execution:
    """How runs are executed. Recorded per run, never hashed into configs."""

    workers: int = 1
    threads_per_worker: int | None = None
    pin: bool = False

    @property
    def parallel(self) -> bool:
        return self.workers > 1


def available_cpus() -> list[int]:
    try:
        return sorted(os.sched_getaffinity(0))
    except AttributeError:  # pragma: no cover - non-Linux
        return list(range(os.cpu_count() or 1))


def physical_core_cpus(cpus: list[int] | None = None) -> list[int]:
    """One logical CPU per physical core (the first SMT sibling), restricted to
    ``cpus``. Falls back to ``cpus`` when the topology is not readable."""
    cpus = available_cpus() if cpus is None else cpus
    allowed = set(cpus)
    seen: set[tuple[str, str]] = set()
    out: list[int] = []
    for c in cpus:
        topo = Path(f"/sys/devices/system/cpu/cpu{c}/topology")
        try:
            core = (topo / "core_id").read_text().strip()
            pkg = (topo / "physical_package_id").read_text().strip()
        except OSError:
            return list(cpus)
        if (pkg, core) not in seen:
            seen.add((pkg, core))
            out.append(c)
    return [c for c in out if c in allowed] or list(cpus)


def default_workers() -> int:
    """``$FPCBENCH_JOBS`` if set, else the number of physical cores available
    (SMT siblings share execution units, which distorts per-run timings)."""
    env = os.environ.get("FPCBENCH_JOBS")
    if env:
        return parse_jobs(env)
    return max(1, len(physical_core_cpus()))


def parse_jobs(value: str | int) -> int:
    """``N``, ``0``/``auto`` (physical cores) or ``all`` (every logical CPU)."""
    s = str(value).strip().lower()
    if s in ("0", "auto"):
        return max(1, len(physical_core_cpus()))
    if s == "all":
        return max(1, len(available_cpus()))
    n = int(s)
    if n < 1:
        raise ValueError(f"jobs must be >= 1, 'auto' or 'all', got {value!r}")
    return n


def worker_env(threads_per_worker: int | None) -> dict[str, str]:
    """Environment overrides for worker processes (applied before they start,
    so libraries that read them at load time, e.g. OpenBLAS, see them)."""
    if threads_per_worker is None:
        return {}
    return {k: str(threads_per_worker) for k in THREAD_ENV_VARS}


class patched_environ:
    """Temporarily set environment variables (for spawning workers)."""

    def __init__(self, updates: dict[str, str]):
        self.updates = updates
        self.saved: dict[str, str | None] = {}

    def __enter__(self):
        for k, v in self.updates.items():
            self.saved[k] = os.environ.get(k)
            os.environ[k] = v
        return self

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        return False


__all__ = [
    "Execution",
    "THREAD_ENV_VARS",
    "available_cpus",
    "default_workers",
    "parse_jobs",
    "physical_core_cpus",
    "worker_env",
]
