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

- ``exec:concurrent``: runs in flight when this one started (memory-aware
  scheduling can run fewer than ``exec:workers`` at once).

For timing-critical experiments use ``--jobs 1`` (or ``max_workers: 1`` in the
experiment YAML); results (sizes, hashes, errors) do not depend on the mode.

Memory: the parent admits a run only while the memory reserved by all runs in
flight stays under a budget (``--mem-limit``, default 80% of MemAvailable once
the workers are up). A run's reservation is an estimate of its peak memory:
``PRIOR_BYTES_PER_VALUE`` per field value, raised (never lowered) to the
largest peak measured for the same compressor times ``LEARNED_MARGIN``. Each
worker's data segment is capped (``RLIMIT_DATA``) at its baseline plus a
generous multiple of the reservation (``CAP_FACTOR``/``CAP_SLACK``, at most the
budget), so a runaway run fails with a MemoryError in its own process instead
of waking the system OOM killer. Such a run is retried once with twice the
reservation, then recorded as an error that ``--resume`` retries. A worker that dies is
replaced; only the run it was executing is affected.

Leaks: each run records the worker's private memory (RssAnon, which excludes
the mapped fields) before it (``mem:worker_anon_bytes``) and how much of it the
run left behind (``mem:retained_bytes``). The parent sums the latter per
compressor and names the worst ones at the end. Workers are replaced after
``max_runs_per_worker`` runs or once their private memory grew by
``RECYCLE_GROWTH``, so a leak cannot accumulate over a long experiment.
Workers use a fixed glibc mmap threshold (``MALLOC_MMAP_THRESHOLD_``) so large
temporaries go back to the OS when freed instead of fragmenting the heap.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

#: Peak memory of one run per field value before any run of that compressor
#: was measured. Measured (NumPy reference PQE, 2026-12-16): Lorenzo + Huffman
#: about 88-96 B/value in compress (int64 temporaries), error metrics about
#: 57 B/value (float64 copies); LibPressio adds its own buffers.
PRIOR_BYTES_PER_VALUE = 128
#: Margin on a measured peak when it is reused as the estimate.
LEARNED_MARGIN = 1.25
#: A run's hard data-segment cap: max(CAP_FACTOR x reservation, reservation +
#: CAP_SLACK), at most the budget. Generous, because the cap counts virtual
#: memory and the estimate resident memory.
CAP_FACTOR = 2
CAP_SLACK = 512 * 2**20
#: Floor for any reservation (interpreter allocations, small fields).
MIN_RESERVATION = 64 * 2**20
#: A worker whose private memory between runs grew by more than this since its
#: first run is replaced (backstop against leaks in native compressors).
RECYCLE_GROWTH = 1 * 2**30
#: Report compressors whose runs left more than this behind in the workers.
LEAK_REPORT_MIN = 64 * 2**20

#: Thread-count variables set in workers when ``threads_per_worker`` is given.
THREAD_ENV_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")


@dataclass(frozen=True)
class Execution:
    """How runs are executed. Recorded per run, never hashed into configs."""

    workers: int = 1
    threads_per_worker: int | None = None
    pin: bool = False
    #: memory budget for runs in flight: bytes, or a fraction of MemAvailable
    #: (``"80%"``, ``"24G"``, ``"0.5"``); None = ``$FPCBENCH_MEM_LIMIT`` or 80%
    mem_limit: str | None = None
    #: replace a worker after this many runs (0 = only on memory growth)
    max_runs_per_worker: int = 200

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


# ---------------------------------------------------------------- memory
_UNITS = {"": 1, "k": 2**10, "m": 2**20, "g": 2**30, "t": 2**40}


def parse_mem(value: str | int | float, available: int | None = None) -> int:
    """Bytes from ``"24G"``, ``"1.5GiB"``, ``"512M"``, ``"80%"``, ``"0.8"``
    (a fraction <= 1 of ``available``) or a plain byte count."""
    s = str(value).strip().lower().replace(" ", "")
    if s.endswith("%") or (re.fullmatch(r"0?\.\d+|1(\.0*)?", s) is not None):
        frac = float(s[:-1]) / 100 if s.endswith("%") else float(s)
        if not 0 < frac <= 1:
            raise ValueError(f"memory fraction must be in (0, 1], got {value!r}")
        return int(frac * (available if available is not None else mem_available()))
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([kmgt]?)(?:i?b)?", s)
    if not m:
        raise ValueError(f"cannot parse memory size {value!r} (e.g. 24G, 512M, 80%)")
    return int(float(m.group(1)) * _UNITS[m.group(2)])


def fmt_bytes(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(n) < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TiB"


def mem_available() -> int:
    """MemAvailable from /proc/meminfo, capped by a cgroup v2 memory.max."""
    avail = None
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
    except OSError:  # pragma: no cover - non-Linux
        pass
    if avail is None:  # pragma: no cover
        avail = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // 2
    try:
        cg = Path("/proc/self/cgroup").read_text().strip().split("::", 1)[-1]
        base = Path("/sys/fs/cgroup") / cg.lstrip("/")
        mx = (base / "memory.max").read_text().strip()
        if mx != "max":
            cur = int((base / "memory.current").read_text())
            avail = min(avail, int(mx) - cur)
    except (OSError, ValueError, IndexError):
        pass
    return max(avail, 0)


def proc_status(key: str) -> int | None:
    """A ``Vm*`` value of this process in bytes (Linux), else None."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(key + ":"):
                    return int(line.split()[1]) * 1024
    except OSError:  # pragma: no cover
        pass
    return None


def reset_peak_rss() -> bool:
    """Reset VmHWM so it measures the next run only (Linux >= 4.0)."""
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
        return True
    except OSError:
        return False


def set_data_limit(nbytes: int | None) -> None:
    """Soft RLIMIT_DATA (private writable memory, Linux >= 4.7); None lifts it."""
    try:
        import resource
    except ImportError:  # pragma: no cover - Windows
        return
    _, hard = resource.getrlimit(resource.RLIMIT_DATA)
    soft = resource.RLIM_INFINITY if nbytes is None else int(nbytes)
    if hard != resource.RLIM_INFINITY and (soft == resource.RLIM_INFINITY or soft > hard):
        soft = hard
    resource.setrlimit(resource.RLIMIT_DATA, (soft, hard))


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
    "CAP_FACTOR",
    "CAP_SLACK",
    "LEAK_REPORT_MIN",
    "RECYCLE_GROWTH",
    "fmt_bytes",
    "mem_available",
    "parse_mem",
    "parse_jobs",
    "physical_core_cpus",
    "worker_env",
]
