"""Experiment runner: expands datasets x compressors x bounds x repeats into runs.

One store, written only by the calling process; runs can execute in worker
processes (see :mod:`fpcbench.parallel`). Two kinds of bound axes:

- ``error_bounds``: a requested bound (abs, rel, pw_rel) passed to the
  compressor (rel converted to abs from the field's value range).
- ``targets``: a quality target (PSNR) that no compressor is given directly.
  A *strategy* turns it into an abs bound: ``convert`` uses SZ3's closed-form
  PSNR -> abs conversion (which assumes uniformly distributed errors), and
  ``search`` bisects the abs bound to the loosest one that still meets the
  target on this field. Comparing the two shows how much rate a MaxAE
  quantizer wastes under an L2-type target. Runs are recorded with
  ``eb_mode = "psnr/<strategy>"`` and ``eb_value = <target dB>``; ``eb_abs``
  is the bound actually passed.
"""

from __future__ import annotations

import gc
import math
import multiprocessing
import os
import shlex
import sys
import tempfile
import time
import traceback
from collections import OrderedDict
from collections import defaultdict, deque
from multiprocessing.connection import wait as mp_wait
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field as PydField

from fpcbench.data import DatasetSpec, load
from fpcbench.errorbound import ErrorBound
from fpcbench.factory import make_compressor, resolve_compressor_spec
from fpcbench.hashing import config_hash, sha256_array, sha256_bytes
from fpcbench.metrics import bound_violations, error_metrics, passthrough_suspect, size_metrics
from fpcbench.parallel import (
    LEAK_REPORT_MIN,
    CAP_FACTOR,
    CAP_SLACK,
    LEARNED_MARGIN,
    MIN_RESERVATION,
    PRIOR_BYTES_PER_VALUE,
    RECYCLE_GROWTH,
    Execution,
    available_cpus,
    fmt_bytes,
    mem_available,
    parse_mem,
    patched_environ,
    physical_core_cpus,
    proc_status,
    reset_peak_rss,
    set_data_limit,
    worker_env,
)
from fpcbench.provenance import cache as rcache
from fpcbench.provenance import (
    ProvenanceStore,
    build_for,
    capture_code_version,
    capture_environment,
)


class BoundSweep(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    mode: Literal["abs", "rel", "pw_rel"]
    value: float | list[float]

    def bounds(self) -> list[ErrorBound]:
        vals = self.value if isinstance(self.value, list) else [self.value]
        return [ErrorBound(self.mode, float(v)) for v in vals]


class TargetSweep(BaseModel):
    """Quality targets, reached through an abs bound chosen by ``strategy``."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    metric: Literal["psnr"] = "psnr"
    value: float | list[float]
    strategy: Literal["convert", "search"]
    tolerance_db: float = PydField(0.05, gt=0, description="search stops once achieved - target < tolerance")
    max_probes: int = PydField(40, ge=2, description="search: compress/decompress evaluations per run")

    def targets(self) -> list[float]:
        return [float(v) for v in (self.value if isinstance(self.value, list) else [self.value])]

    @property
    def eb_mode(self) -> str:
        return f"{self.metric}/{self.strategy}"


class EnvironmentSettings(BaseModel):
    """Recorded, never hashed into configs."""

    model_config = ConfigDict(frozen=True, extra="allow")
    threads: int | None = None


def expand_spec(path: Path, _seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Experiment YAML with two conveniences resolved (paths relative to the file):

    ``compressors_from: other.yaml``
        use the ``compressors`` of another experiment file (itself expanded), so a
        variant (e.g. all fields instead of a hand-picked set) keeps the same arms
        when arms are added to the original. Not combinable with ``compressors``.
    ``datasets_from: [{catalog, datasets, exclude}]``
        append a ``ref`` for every field of the listed catalog datasets (``all`` for
        every dataset), in manifest order, minus fields matching an ``exclude`` glob
        on ``Dataset/field`` (e.g. ``"Hurricane-ISABEL/*.log10"``).
    """
    import fnmatch

    from fpcbench.catalog import Catalog

    path = Path(path).resolve()
    if path in _seen:
        raise ValueError(f"compressors_from cycle: {' -> '.join(str(p) for p in (*_seen, path))}")
    doc = dict(yaml.safe_load(path.read_text()) or {})
    src = doc.pop("compressors_from", None)
    if src is not None:
        if "compressors" in doc:
            raise ValueError(f"{path.name}: give either compressors or compressors_from, not both")
        doc["compressors"] = expand_spec(path.parent / src, (*_seen, path))["compressors"]
    gens = doc.pop("datasets_from", None) or []
    if isinstance(gens, dict):
        gens = [gens]
    datasets = list(doc.get("datasets") or [])
    for g in gens:
        unknown = set(g) - {"catalog", "datasets", "exclude", "subset"}
        if unknown:
            raise ValueError(f"datasets_from: unknown keys {sorted(unknown)}")
        cat = Catalog.load(g["catalog"])
        names = list(cat.datasets) if g.get("datasets", "all") == "all" else list(g["datasets"])
        excl = list(g.get("exclude") or [])
        for ds in names:
            for e in cat.dataset_fields(ds):
                key = f"{ds}/{e.name}"
                if any(fnmatch.fnmatchcase(key, pat) for pat in excl):
                    continue
                entry: dict[str, Any] = {"ref": f"{cat.name}:{key}"}
                if g.get("subset"):
                    entry["subset"] = g["subset"]
                if entry not in datasets:
                    datasets.append(entry)
    doc["datasets"] = datasets
    return doc


class Experiment(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    description: str | None = None
    datasets: list[DatasetSpec]
    error_bounds: list[BoundSweep] = []
    targets: list[TargetSweep] = []
    compressors: list[dict[str, Any]]
    repeats: int = PydField(1, ge=1)
    timing_iterations: int = PydField(1, ge=1, description="timed iterations per run")
    warmup: bool = PydField(True, description="one untimed-for-analysis warm-up iteration (stored as iteration 0)")
    stage_stats: bool = True
    backend: str = "reference"
    max_workers: int | None = PydField(
        None, ge=1, description="cap on parallel worker processes (1 = serial, for timing-critical "
        "experiments); not hashed")
    environment: EnvironmentSettings = EnvironmentSettings()
    report: dict[str, Any] = PydField(default_factory=dict, description="hints for `fpcbench report`; not hashed")

    @classmethod
    def from_yaml(cls, text: str) -> "Experiment":
        return cls.model_validate(yaml.safe_load(text))

    @classmethod
    def from_file(cls, path: Path) -> tuple["Experiment", str]:
        """Load an experiment file, expanding ``compressors_from`` and ``datasets_from``.

        Returns the experiment and the expanded YAML. Store the expanded text as the
        spec, so the record does not depend on the other files staying the same.
        """
        text = Path(path).read_text()
        doc = yaml.safe_load(text) or {}
        if not any(k in doc for k in ("compressors_from", "datasets_from")):
            return cls.from_yaml(text), text
        expanded = expand_spec(Path(path))
        out = (f"# Expanded from {Path(path).name}; compressors_from and datasets_from are inlined.\n"
               + yaml.safe_dump(expanded, sort_keys=False, width=120))
        return cls.model_validate(expanded), out

    def resolved(self) -> dict[str, Any]:
        """Hashable form: compressor specs resolved to full configs. Environment
        settings, report hints and machine-local paths of catalog fields excluded."""
        d = self.model_dump(mode="python", exclude={"environment", "report", "description", "max_workers"})
        d["compressors"] = [resolve_compressor_spec(c) for c in self.compressors]
        for ds in d["datasets"]:
            if ds.get("ref"):
                ds.pop("path", None)
        return d


def _timed(fn, iterations: int, warmup: bool) -> tuple[Any, list[int]]:
    samples = []
    result = None
    for _ in range(iterations + int(warmup)):  # with warm-up, iteration 0 is the warm-up
        t0 = time.perf_counter_ns()
        result = fn()
        samples.append(time.perf_counter_ns() - t0)
    return result, samples


def psnr_to_abs_sz3(psnr: float, value_range: float, threshold: float = 0.99) -> float:
    """SZ3's PSNR -> abs bound conversion (``computeABSErrBoundFromPSNR`` in
    SZ3 ``utils/Statistic.hpp``). It assumes errors are uniform in
    [-eb, eb] (MSE = eb^2/3), with a small safety margin."""
    v1 = psnr + 10 * math.log10(1 - 2.0 / 3.0 * threshold)
    return value_range * 10 ** (v1 / -20)


def _probe(comp, x: np.ndarray, eb_abs: float) -> tuple[int, float]:
    """Compressed size and PSNR at a given abs bound."""
    fast = getattr(comp, "compress_with_reconstruction", None)
    if fast is not None:
        enc, y = fast(x, ErrorBound("abs", eb_abs))
    else:
        enc = comp.compress(x, ErrorBound("abs", eb_abs))
        y = np.asarray(comp.decompress(enc)).reshape(x.shape)
    return enc.nbytes, error_metrics(x, y)["error:psnr"]


def search_bound_for_psnr(
    probe: Callable[[float], tuple[int, float]],
    target: float,
    start: float,
    *,
    tolerance_db: float = 0.05,
    max_probes: int = 40,
    rel_width: float = 1e-3,
) -> tuple[float | None, list[tuple[float, int, float]]]:
    """Loosest abs bound whose PSNR meets ``target``.

    Brackets geometrically from ``start``, then bisects in log space. PSNR is
    not strictly monotone in the bound for every compressor, so the result is
    the feasible probe with the *smallest compressed size*, not merely the
    largest feasible bound. Returns ``(bound or None, trace)`` with trace
    entries ``(eb_abs, bytes, psnr)``.
    """
    trace: list[tuple[float, int, float]] = []

    def ev(eb: float) -> bool:
        nbytes, p = probe(eb)
        trace.append((eb, nbytes, p))
        return p >= target

    lo = hi = None  # lo: feasible, hi: infeasible
    eb = start
    if ev(eb):
        lo = eb
        while len(trace) < max_probes:
            eb *= 4
            if ev(eb):
                lo = eb
            else:
                hi = eb
                break
    else:
        hi = eb
        while len(trace) < max_probes and eb > 1e-300:
            eb /= 4
            if ev(eb):
                lo = eb
                break
            hi = eb
    if lo is not None and hi is not None:
        while len(trace) < max_probes and hi / lo > 1 + rel_width:
            best_p = min(p for e, _, p in trace if p >= target)
            if best_p - target < tolerance_db:
                break
            mid = math.sqrt(lo * hi)
            if ev(mid):
                lo = mid
            else:
                hi = mid
    feasible = [t for t in trace if t[2] >= target]
    if not feasible:
        return None, trace
    best = min(feasible, key=lambda t: (t[1], -t[0]))
    return best[0], trace


@dataclass(frozen=True)
class _Task:
    """One run: everything a worker needs except the field and the compressor."""

    field: str  # field sha256
    comp: int  # index into Experiment.compressors
    eb_mode: str
    eb_value: float
    eb: ErrorBound | None
    ts: TargetSweep | None
    rep: int
    vrange: float
    key: dict[str, Any]
    label: str
    cache: tuple[str, str, str] | None = None  # (result key, timing key, code fingerprint) hashes
    n_values: int = 0  # field size, for memory estimates
    nbytes: int = 0


@dataclass(frozen=True)
class _Context:
    """Per-experiment settings shared by every worker (picklable)."""

    compressors: list[dict[str, Any]]
    backend: str
    stage_stats: bool
    timing_iterations: int
    warmup: bool
    config_hashes: dict[int, str]
    field_paths: dict[str, str]


def _make(cspec: dict[str, Any], backend: str, **kw):
    return make_compressor(cspec, **({} if "pressio" in cspec else {"backend": backend, **kw}))


def _make_stats(cspec: dict[str, Any], backend: str, stage_stats: bool):
    if not stage_stats or "pressio" in cspec:
        return None
    from fpcbench.pqe import PQStats

    stats = PQStats()
    return _make(cspec, backend, hooks=[stats]), stats


def _execute(task: _Task, x: np.ndarray, comp, stats_comp, ctx: _Context,
             exec_metrics: dict[str, float]) -> tuple[dict[str, Any], str]:
    """Run one task. Returns ``(ProvenanceStore.add_run kwargs, log line)``;
    never raises (failures become error rows)."""
    started = _now()
    eb_abs = math.nan
    eb, ts, eb_value, vrange = task.eb, task.ts, task.eb_value, task.vrange
    try:
        extra: dict[str, Any] = {"info:compressor": comp.name}
        if ts is None and eb.mode == "rel" and not vrange:
            raise ValueError("constant field (value range 0): a value-range-relative bound is 0, "
                             "so the run is not lossy; excluded by design")
        if ts is None:
            eb_abs = eb.value if eb.mode == "pw_rel" else eb.to_abs(value_range=vrange)
            passed = eb if eb.mode == "pw_rel" else ErrorBound("abs", eb_abs)
            check_eb = eb
        else:
            start = psnr_to_abs_sz3(eb_value, vrange)
            if ts.strategy == "convert":
                eb_abs = start
            else:
                found, trace = search_bound_for_psnr(
                    lambda e: _probe(comp, x, e), eb_value, start,
                    tolerance_db=ts.tolerance_db, max_probes=ts.max_probes,
                )
                extra["search:probes"] = len(trace)
                extra["search:trace"] = [list(t) for t in trace]
                if found is None:
                    raise RuntimeError(f"no probed bound reaches PSNR {eb_value} dB")
                eb_abs = found
            extra["target:psnr"] = eb_value
            extra["target:convert_abs"] = start
            passed = check_eb = ErrorBound("abs", eb_abs)
        enc, t_c = _timed(lambda: comp.compress(x, passed), ctx.timing_iterations, ctx.warmup)
        y, t_d = _timed(lambda: comp.decompress(enc), ctx.timing_iterations, ctx.warmup)
        y = np.asarray(y).reshape(x.shape)
        metrics: dict[str, Any] = {}
        metrics.update(size_metrics(x, enc.nbytes))
        metrics.update(error_metrics(x, y))
        metrics.update({f"size:{k}": v for k, v in enc.sections.items()})
        nviol = bound_violations(x, y, check_eb, eb_abs)
        metrics["error:bound_violations"] = nviol
        metrics.update(extra)
        status = "ok" if nviol == 0 else "bound_violated"
        if ts is not None:
            metrics["target:achieved_minus_target"] = metrics["error:psnr"] - eb_value
            if status == "ok" and metrics["error:psnr"] < eb_value:
                status = "target_missed"
        if stats_comp is not None and task.rep == 0:
            stats_comp[0].compress(x, passed)
            metrics.update(stats_comp[1].metrics())
        metrics.update(exec_metrics)
        row = dict(
            **task.key, eb_abs=eb_abs, status=status,
            compressed_bytes=enc.nbytes, compressed_sha256=sha256_bytes(enc.payload),
            output_sha256=sha256_array(y), started_at=started,
            timings={"compress": t_c, "decompress": t_d}, metrics=metrics,
        )
        msg = (
            f"{task.label}: CR={metrics['size:compression_ratio']:.2f} "
            f"PSNR={metrics['error:psnr']:.1f} viol={nviol}"
            + (f" status={status}" if status != "ok" else "")
            + (" SUSPECT: lossless at CR~1, input probably stored uncompressed"
               if passthrough_suspect(metrics["size:compression_ratio"], metrics["error:max_abs"], eb_abs) else "")
        )
        return row, msg
    except Exception as e:  # recorded, experiment continues
        row = dict(
            **task.key, eb_abs=eb_abs if math.isfinite(eb_abs) else -1.0, status="error",
            started_at=started, error="".join(traceback.format_exception(e)),
            metrics={"info:compressor": comp.name, **exec_metrics},
        )
        return row, f"{task.label}: ERROR {e!r}"


# ---------------------------------------------------------------- worker side
_W: dict[str, Any] = {}


def _worker_field(sha: str) -> np.ndarray:
    cache: OrderedDict = _W["fields"]
    if sha in cache:
        cache.move_to_end(sha)
        return cache[sha]
    while len(cache) >= 2:
        cache.popitem(last=False)
    # Copy-on-write map of the parent's .npy: pages are shared between workers
    # through the page cache, and the array is writable for compressors that
    # insist on it (writes stay private and never reach the file).
    x = np.load(_W["ctx"].field_paths[sha], mmap_mode="c")
    np.add.reduce(x, axis=None)  # touch every page now, not inside a timed iteration
    cache[sha] = x
    return x


def _worker_comp(i: int):
    comps = _W["comps"]
    if i not in comps:
        ctx: _Context = _W["ctx"]
        cspec = ctx.compressors[i]
        comp = _make(cspec, ctx.backend)
        if comp.config_hash() != ctx.config_hashes[i]:
            raise RuntimeError(f"worker built a different config for compressor {i}: "
                               f"{comp.config_hash()} != {ctx.config_hashes[i]}")
        comps[i] = (comp, _make_stats(cspec, ctx.backend, ctx.stage_stats))
    return comps[i]


def _measured(fn, reservation: int | None):
    """Run ``fn`` with this process's data segment capped at its current size
    plus ``reservation`` bytes; return ``(result, peak RSS above the start or None)``."""
    rss0 = proc_status("VmRSS")
    hwm_ok = reset_peak_rss()
    data0 = proc_status("VmData")
    if reservation is not None and data0 is not None:
        set_data_limit(data0 + reservation)
    try:
        out = fn()
    finally:
        if reservation is not None:
            set_data_limit(None)
    hwm = proc_status("VmHWM") if hwm_ok else None
    return out, (max(hwm - rss0, 0) if hwm is not None and rss0 is not None else None)


def _worker_main(conn, ctx: _Context, execution: Execution, cpu: int) -> None:
    """Worker process: one task at a time over a pipe (``None`` stops it)."""
    if cpu >= 0:
        os.sched_setaffinity(0, {cpu})
    _W.update(ctx=ctx, fields=OrderedDict(), comps={}, exec_metrics={
        "exec:workers": execution.workers,
        "exec:threads_per_worker": execution.threads_per_worker or 0,
        "exec:cpu": cpu,
    })
    # OpenBLAS allocates its work buffer on first use; do that now, outside any
    # run's memory cap (np.corrcoef in the error metrics goes through BLAS).
    np.dot(np.ones((64, 64)), np.ones((64, 64)))
    conn.send(("ready", None))
    while True:
        msg = conn.recv()
        if msg is None:
            return
        task, field_path, chash, reservation = msg
        gc.collect()
        anon0 = proc_status("RssAnon")  # private memory only: excludes the mapped fields
        ctx.field_paths.setdefault(task.field, field_path)
        ctx.config_hashes.setdefault(task.comp, chash)
        try:
            comp, stats_comp = _worker_comp(task.comp)
            x = _worker_field(task.field)
            (row, line), peak = _measured(
                lambda: _execute(task, x, comp, stats_comp, ctx, _W["exec_metrics"]), reservation)
        except Exception as e:  # building the compressor or mapping the field failed
            row = dict(**task.key, eb_abs=-1.0, status="error", started_at=_now(),
                       error="".join(traceback.format_exception(e)), metrics=dict(_W["exec_metrics"]))
            line, peak = f"{task.label}: ERROR {e!r}", None
        oom = row["status"] == "error" and "MemoryError" in (row.get("error") or "")
        gc.collect()
        anon1 = proc_status("RssAnon")
        conn.send(("done", (row, line, peak, oom, anon0, anon1)))


# ---------------------------------------------------------------- parent side
def run_experiment(
    exp: Experiment,
    store: ProvenanceStore,
    *,
    spec_yaml: str | None = None,
    allow_dirty: bool = False,
    resume: str | None = None,
    repo: str | None = None,
    pip_freeze: bool = True,
    execution: Execution | None = None,
    scratch_dir: str | Path | None = None,
    cache: rcache.CacheMode = "full",
    log=print,
) -> str:
    """Run (or resume) an experiment and return its id.

    ``execution`` (default: serial) sets the number of worker processes, the
    per-worker thread cap and CPU pinning; ``exp.max_workers`` caps it. Results
    do not depend on it; each run records it as ``exec:*`` metrics. Parallel
    runs map fields from ``.npy`` copies in ``scratch_dir`` (default: next to
    the store, removed afterwards).

    ``cache`` (see :mod:`fpcbench.provenance.cache`): ``full`` reuses an earlier
    computed run of any experiment in this store when its result key *and*
    timing key match; ``results`` also reuses runs whose timings are not
    comparable (other machine or execution settings), without their timings;
    ``off`` recomputes everything.
    """
    if cache not in rcache.CACHE_MODES:
        raise ValueError(f"cache must be one of {rcache.CACHE_MODES}, got {cache!r}")
    execution = execution or Execution()
    if exp.max_workers is not None and execution.workers > exp.max_workers:
        log(f"experiment caps workers at {exp.max_workers} (requested {execution.workers})")
        execution = replace(execution, workers=exp.max_workers)
    code = capture_code_version(repo, allow_dirty=allow_dirty)
    env = capture_environment(pip_freeze=pip_freeze, extra={"settings": exp.environment.model_dump()})
    code_id = store.add_code_version(code)
    env_id = store.add_environment(env)
    if resume:
        row = store.query("SELECT code_id, env_id FROM experiment WHERE experiment_id=?", (resume,))
        if not row:
            raise KeyError(f"no experiment {resume}")
        if row[0]["code_id"] != code_id or row[0]["env_id"] != env_id:
            raise RuntimeError("cannot resume: code or environment differs from the original experiment")
        exp_id = resume
    else:
        exp_id = store.start_experiment(
            name=exp.name,
            spec_yaml=spec_yaml if spec_yaml is not None else yaml.safe_dump(exp.model_dump(mode="json")),
            spec_hash=config_hash(exp.resolved()),
            code_id=code_id,
            env_id=env_id,
            command_line=shlex.join(sys.argv),
        )

    # (eb_mode, eb_value, requested ErrorBound or None, TargetSweep or None)
    axes: list[tuple[str, float, ErrorBound | None, TargetSweep | None]] = []
    for sweep in exp.error_bounds:
        for eb in sweep.bounds():
            axes.append((eb.mode, eb.value, eb, None))
    for ts in exp.targets:
        for t in ts.targets():
            axes.append((ts.eb_mode, t, None, ts))

    cctx = (rcache.make_context(cache, env, execution, exp.timing_iterations, exp.warmup)
            if cache != "off" else None)
    per_comp = len(axes) * exp.repeats
    progress = _Progress(len(exp.datasets) * len(exp.compressors) * per_comp, log)
    pool = _Pool(exp, store, execution, scratch_dir, log, progress) if execution.parallel else None
    try:
        for ds in exp.datasets:
            src = None
            if ds.path:
                src = store.add_source_file(ds.path, dataset=ds.dataset, origin_url=ds.origin_url)
                if ds.ref:
                    expected = ds.expected_sha256
                    if expected is None:
                        log(f"WARNING {ds.ref}: no recorded checksum; run `fpcbench data fetch` to record one")
                    elif expected != src:
                        from fpcbench.catalog import ChecksumMismatch

                        raise ChecksumMismatch(f"{ds.ref}: file sha256 {src} != recorded {expected}")
            x = load(ds)
            fsha = store.add_field(x, name=ds.name, locator=ds.locator, source_sha256=src)
            finite = x[np.isfinite(x)]
            vrange = float(finite.max().astype(np.float64) - finite.min().astype(np.float64)) if finite.size else 0.0
            del finite

            for ci, cspec in enumerate(exp.compressors):
                try:
                    comp = _make(cspec, exp.backend)
                except Exception as e:  # e.g. LibPressio or a plugin missing: record, continue
                    _record_unavailable(store, exp_id, fsha, cspec, axes, exp.repeats, e)
                    progress.skip("unavailable", per_comp,
                                  f"{ds.name} {cspec.get('name') or cspec}: UNAVAILABLE {e!r}")
                    continue
                chash = store.add_compressor_config(comp)
                build_id = store.add_build(build_for(comp))
                fp_hash = None
                if cctx is not None:
                    fp = rcache.code_fingerprint(comp)
                    if fp is None:
                        log(f"{ds.name} {comp.name}: source of a component not found; not cached")
                    else:
                        fp_hash = store.add_code_fingerprint(fp)
                tasks = []
                for eb_mode, eb_value, eb, ts in axes:
                    for rep in range(exp.repeats):
                        key = dict(
                            experiment_id=exp_id, field_sha256=fsha, config_hash=chash, build_id=build_id,
                            scope="end_to_end", eb_mode=eb_mode, eb_value=eb_value, repeat=rep,
                        )
                        if store.has_ok_run(**key):
                            progress.skip("already done")
                            continue
                        label = f"{ds.name} {comp.name} {eb_mode}={eb_value:g} rep={rep}"
                        ckeys = None
                        if fp_hash is not None:
                            ckeys = _cache_keys(store, cctx, fp_hash, key, ts, exp.stage_stats)
                            hit = store.find_cached_run(ckeys[0], ckeys[1], require_timing=cache == "full",
                                                        exclude_experiment=exp_id)
                            if hit is not None:
                                src_id, tmatch = hit
                                store.reuse_run(src_id, experiment_id=exp_id, copy_timings=tmatch,
                                                result_key=ckeys[0], timing_key=ckeys[1],
                                                code_fingerprint=fp_hash)
                                progress.skip("reused", msg=f"{label}: reused run {src_id[:8]}"
                                              + ("" if tmatch else " (results only, timings not comparable)"))
                                continue
                        tasks.append(_Task(
                            field=fsha, comp=ci, eb_mode=eb_mode, eb_value=eb_value, eb=eb, ts=ts, rep=rep,
                            vrange=vrange, key=key, label=label, cache=ckeys,
                            n_values=int(x.size), nbytes=int(x.nbytes),
                        ))
                if not tasks:
                    continue
                if pool is not None:
                    pool.add_field(fsha, x)
                    pool.submit(ci, chash, tasks)
                    continue
                ctx = _Context(exp.compressors, exp.backend, exp.stage_stats, exp.timing_iterations,
                               exp.warmup, {ci: chash}, {})
                stats_comp = _make_stats(cspec, exp.backend, exp.stage_stats)
                serial = {"exec:workers": 1, "exec:threads_per_worker": execution.threads_per_worker or 0,
                          "exec:cpu": -1}
                for task in tasks:
                    (row, msg), peak = _measured(lambda: _execute(task, x, comp, stats_comp, ctx, serial), None)
                    row["metrics"] = {**row.get("metrics", {}), "exec:concurrent": 1,
                                      **({"mem:peak_rss_bytes": peak} if peak is not None else {})}
                    _record(store, task, row)
                    progress.skip("computed", msg=msg)
            del x
        if pool is not None:
            pool.pump(block=True)
    finally:
        if pool is not None:
            pool.close()
    log(progress.summary() + (" (--no-cache to recompute reused runs)" if progress.counts.get("reused") else ""))
    store.finish_experiment(exp_id)
    return exp_id


def _cache_keys(store: ProvenanceStore, cctx: rcache.CacheContext, fp_hash: str, key: dict[str, Any],
                ts: TargetSweep | None, stage_stats: bool) -> tuple[str, str, str]:
    rkey = rcache.result_key(
        ctx=cctx, code_fp=fp_hash, field_sha256=key["field_sha256"], config_hash_=key["config_hash"],
        build_id=key["build_id"], scope=key["scope"], stage_pos=key.get("stage_pos", -1),
        eb_mode=key["eb_mode"], eb_value=key["eb_value"], repeat=key["repeat"],
        target=ts.model_dump(mode="python", exclude={"value"}) if ts is not None else None,
        stage_stats=stage_stats,
    )
    rh = store.add_cache_key(rkey)
    th = store.add_cache_key(rcache.timing_key(cctx, rh))
    return rh, th, fp_hash


def _record(store: ProvenanceStore, task: _Task, row: dict[str, Any]) -> None:
    """Store a computed run; ok runs are registered as cache sources."""
    with store.transaction():
        rid = store.add_run(**row)
        if task.cache is not None and row["status"] == "ok":
            rh, th, fp = task.cache
            store.record_run_cache(rid, result_key=rh, timing_key=th, code_fingerprint=fp)


class _Progress:
    """``[done/total]`` with the total fixed up front; runs that are already
    finished, reused from the cache or unavailable count as done at once."""

    def __init__(self, total: int, log):
        self.total, self.log = total, log
        self.done = 0
        self.counts: dict[str, int] = defaultdict(int)

    def skip(self, kind: str, n: int = 1, msg: str | None = None) -> None:
        self.done += n
        self.counts[kind] += n
        if msg is not None:
            self.log(f"[{self.done}/{self.total}] {msg}")

    def summary(self) -> str:
        order = ("computed", "reused", "already done", "unavailable")
        parts = [f"{self.counts[k]} {k}" for k in order if self.counts.get(k)]
        return f"{self.total} runs: " + ", ".join(parts or ["none"])


class _Worker:
    def __init__(self, proc, conn, cpu: int):
        self.proc, self.conn, self.cpu = proc, conn, cpu
        self.item: _Item | None = None
        self.concurrent = 0  # runs in flight when the current one started
        self.runs = 0
        self.anon_start: int | None = None


@dataclass
class _Item:
    task: _Task
    reservation: int
    attempt: int = 0


class _Pool:
    """Worker processes with memory-aware admission; the parent is the only
    writer to the store. See :mod:`fpcbench.parallel` for the memory model."""

    def __init__(self, exp: Experiment, store: ProvenanceStore, execution: Execution,
                 scratch_dir: str | Path | None, log, progress: _Progress):
        self.store, self.log, self.execution, self.progress = store, log, execution, progress
        base = Path(scratch_dir or os.environ.get("FPCBENCH_SCRATCH") or store.path.resolve().parent)
        base.mkdir(parents=True, exist_ok=True)
        # Not /tmp: it is often tmpfs (RAM) and fields can be large.
        self.tmp = tempfile.TemporaryDirectory(prefix=".fpcbench-fields-", dir=base)
        self.ctx = _Context(exp.compressors, exp.backend, exp.stage_stats, exp.timing_iterations,
                            exp.warmup, {}, {})
        self.mp = multiprocessing.get_context("spawn")  # fresh interpreters: thread env vars apply at import
        self.workers: list[_Worker] = []
        self.queue: deque[_Item] = deque()
        self.budget = 0
        self.reserved = 0
        self.learned: dict[int, float] = {}  # compressor index -> peak bytes per value
        self.hog: tuple[float, str] | None = None  # largest measured peak and its run
        self.retained: dict[str, tuple[int, int]] = {}  # compressor -> (runs, bytes kept after them)
        self.recycled_for_growth = 0
        self.cpus: list[int] = []

    # ------------------------------------------------------------ workers
    def _spawn(self, cpu: int) -> _Worker:
        parent, child = self.mp.Pipe()
        env = worker_env(self.execution.threads_per_worker)
        # fixed mmap threshold: large arrays are returned to the OS when freed,
        # so the data-segment cap measures what a run really holds
        env.setdefault("MALLOC_MMAP_THRESHOLD_", str(1 << 20))
        with patched_environ(env):
            proc = self.mp.Process(target=_worker_main, args=(child, self.ctx, self.execution, cpu), daemon=True)
            proc.start()
        child.close()
        return _Worker(proc, parent, cpu)

    def _start(self) -> None:
        n = self.execution.workers
        if self.execution.pin:
            cpus = physical_core_cpus()
            if n > len(cpus):
                cpus = available_cpus()
            self.cpus = [cpus[i % len(cpus)] for i in range(n)]
        else:
            self.cpus = [-1] * n
        self.workers = [self._spawn(c) for c in self.cpus]
        for w in self.workers:
            if w.conn.recv()[0] != "ready":  # pragma: no cover
                raise RuntimeError("worker failed to start")
        # Budget measured now, with the workers' interpreters and imports resident.
        avail = mem_available()
        spec = self.execution.mem_limit or os.environ.get("FPCBENCH_MEM_LIMIT") or "80%"
        self.budget = parse_mem(spec, avail)
        self.log(f"{n} workers, memory budget for runs {fmt_bytes(self.budget)} "
                 f"({spec} of {fmt_bytes(avail)} available)")

    # ------------------------------------------------------------ memory
    def _estimate(self, task: _Task) -> int:
        # Measured peaks only ever raise the estimate: RSS high-water marks miss
        # memory a run reuses from the worker's heap, so they can undercount.
        bpv = max(PRIOR_BYTES_PER_VALUE, self.learned.get(task.comp, 0.0) * LEARNED_MARGIN)
        return int(max(bpv * task.n_values, MIN_RESERVATION))

    def _cap(self, reservation: int) -> int:
        """Hard limit for one run's data segment: well above the estimate (a
        backstop against runaways, not an accounting tool), at most the budget."""
        return min(max(CAP_FACTOR * reservation, reservation + CAP_SLACK), max(self.budget, reservation))

    # ------------------------------------------------------------ queue
    def add_field(self, sha: str, x: np.ndarray) -> None:
        if sha not in self.ctx.field_paths:
            path = Path(self.tmp.name) / f"{sha}.npy"
            np.save(path, x, allow_pickle=False)
            self.ctx.field_paths[sha] = str(path)

    def submit(self, ci: int, chash: str, tasks: list[_Task]) -> None:
        self.ctx.config_hashes[ci] = chash
        if not self.workers:
            self._start()
        for t in tasks:
            self.queue.append(_Item(t, 0))
        self.pump(block=False)

    def _busy(self) -> list[_Worker]:
        return [w for w in self.workers if w.item is not None]

    def _admit(self) -> None:
        """Start queued runs in order while their reservations fit the budget.
        The head of the queue waits for memory (no overtaking), so large fields
        automatically run with fewer concurrent workers. A run larger than the
        whole budget runs alone, capped at the budget."""
        for w in self.workers:
            if not self.queue:
                return
            if w.item is not None:
                continue
            item = self.queue[0]
            if not item.reservation:
                item.reservation = self._estimate(item.task)
            busy = self._busy()
            if busy and self.reserved + item.reservation > self.budget:
                return
            if not busy and item.reservation > self.budget:
                self.log(f"{item.task.label}: estimated {fmt_bytes(item.reservation)} exceeds the budget "
                         f"{fmt_bytes(self.budget)}; running it alone, capped at the budget")
                item.reservation = self.budget
            self.queue.popleft()
            t = item.task
            w.item = item
            w.concurrent = len(busy) + 1
            self.reserved += item.reservation
            w.conn.send((t, self.ctx.field_paths[t.field], self.ctx.config_hashes[t.comp], self._cap(item.reservation)))

    def pump(self, *, block: bool) -> None:
        """Admit runs and record finished ones; with ``block``, until all are done."""
        while True:
            self._admit()
            busy = self._busy()
            if not busy:
                if self.queue:  # pragma: no cover - _admit always starts one on an idle pool
                    continue
                return
            ready = mp_wait([w.conn for w in busy] + [w.proc.sentinel for w in busy],
                            timeout=None if block else 0)
            if not ready and not block:
                return
            for w in busy:
                if w.conn in ready:
                    try:
                        kind, payload = w.conn.recv()
                    except (EOFError, OSError):
                        self._died(w)
                        continue
                    self._finished(w, *payload)
                elif w.proc.sentinel in ready:
                    self._died(w)

    def _release(self, w: _Worker) -> _Item:
        item, w.item = w.item, None
        self.reserved -= item.reservation
        return item

    def _retry(self, item: _Item, why: str) -> bool:
        """Requeue once with twice the reservation (at most the budget)."""
        if item.attempt >= 1 or self._cap(item.reservation) >= self.budget:
            return False
        new = min(2 * item.reservation, self.budget)
        self.log(f"{item.task.label}: {why} with {fmt_bytes(item.reservation)} reserved; "
                 f"retrying with {fmt_bytes(new)}")
        self.queue.appendleft(_Item(item.task, new, item.attempt + 1))
        return True

    def _finished(self, w: _Worker, row, line, peak, oom, anon0, anon1) -> None:
        concurrent = w.concurrent
        item = self._release(w)
        t = item.task
        retained = anon1 - anon0 if anon0 is not None and anon1 is not None else None
        if retained is not None:
            name = (row.get("metrics") or {}).get("info:compressor", f"compressor {t.comp}")
            n, tot = self.retained.get(name, (0, 0))
            self.retained[name] = (n + 1, tot + retained)
        w.runs += 1
        if w.anon_start is None:
            w.anon_start = anon0
        if peak is not None and t.n_values:
            bpv = peak / t.n_values
            if bpv > self.learned.get(t.comp, 0.0):
                self.learned[t.comp] = bpv
            if self.hog is None or peak > self.hog[0]:
                self.hog = (peak, t.label)
        if oom and self._retry(item, "out of memory"):
            return
        row["metrics"] = {**row.get("metrics", {}), "exec:concurrent": concurrent,
                          "mem:reserved_bytes": item.reservation,
                          **({"mem:peak_rss_bytes": peak} if peak is not None else {}),
                          **({"mem:worker_anon_bytes": anon0} if anon0 is not None else {}),
                          **({"mem:retained_bytes": retained} if retained is not None else {})}
        if oom:
            row["error"] = (f"run exceeded its memory cap of {fmt_bytes(self._cap(item.reservation))} above the worker's "
                            f"baseline (budget {fmt_bytes(self.budget)}); --mem-limit raises the budget\n"
                            + (row.get("error") or ""))
        _record(self.store, t, row)
        self.progress.skip("computed", msg=line)
        self._maybe_recycle(w, anon1)

    def _maybe_recycle(self, w: _Worker, anon: int | None) -> None:
        """Replace a worker after ``max_runs_per_worker`` runs, or once its
        private memory between runs grew by more than ``RECYCLE_GROWTH``, so a
        slow leak in a compressor cannot build up over an experiment."""
        limit = self.execution.max_runs_per_worker
        grown = anon is not None and w.anon_start is not None and anon - w.anon_start > RECYCLE_GROWTH
        if not ((limit and w.runs >= limit) or grown):
            return
        if grown:
            self.log(f"worker on cpu {w.cpu}: private memory grew by {fmt_bytes(anon - w.anon_start)} "
                     f"over {w.runs} runs; replacing it")
            self.recycled_for_growth += 1
        w.conn.send(None)
        w.proc.join(timeout=10)
        if w.proc.is_alive():  # pragma: no cover
            w.proc.kill()
        new = self._spawn(w.cpu)
        if new.conn.recv()[0] != "ready":  # pragma: no cover
            raise RuntimeError("replacement worker failed to start")
        self.workers[self.workers.index(w)] = new

    def _died(self, w: _Worker) -> None:
        w.proc.join(timeout=5)
        code = w.proc.exitcode
        item = self._release(w)
        t = item.task
        how = f"signal {-code}" if code is not None and code < 0 else f"exit code {code}"
        hint = " (SIGKILL: likely the system OOM killer)" if code == -9 else ""
        # replace the worker, same CPU
        idx = self.workers.index(w)
        self.workers[idx] = self._spawn(w.cpu)
        if self.workers[idx].conn.recv()[0] != "ready":  # pragma: no cover
            raise RuntimeError("replacement worker failed to start")
        if self._retry(item, f"worker died ({how}{hint})"):
            return
        row = dict(**t.key, eb_abs=-1.0, status="error", started_at=_now(),
                   error=f"worker process died ({how}){hint} while running {t.label} with "
                         f"{fmt_bytes(item.reservation)} reserved; --resume retries it",
                   metrics={"exec:workers": self.execution.workers,
                            "exec:threads_per_worker": self.execution.threads_per_worker or 0,
                            "exec:cpu": w.cpu, "mem:reserved_bytes": item.reservation})
        _record(self.store, t, row)
        self.progress.skip("computed", msg=f"{t.label}: WORKER DIED ({how}){hint}")

    def close(self) -> None:
        for w in self.workers:
            try:
                w.conn.send(None)
            except (OSError, BrokenPipeError):
                pass
        for w in self.workers:
            w.proc.join(timeout=10)
            if w.proc.is_alive():  # pragma: no cover
                w.proc.kill()
        if self.hog is not None:
            self.log(f"largest measured run: {fmt_bytes(self.hog[0])} ({self.hog[1]})")
        leaky = sorted(((tot, n, name) for name, (n, tot) in self.retained.items()
                        if tot > LEAK_REPORT_MIN), reverse=True)
        if leaky:
            self.log("memory kept by workers after runs (possible leaks; first runs include one-time "
                     "allocations): " + ", ".join(f"{name} {fmt_bytes(tot)} over {n} runs"
                                                   for tot, n, name in leaky))
        self.tmp.cleanup()


def _record_unavailable(store, exp_id, fsha, cspec, axes, repeats, exc) -> None:
    """Error rows for a compressor that could not be constructed, so the report
    shows it instead of silently dropping it. The build is a placeholder."""
    from fpcbench.provenance.capture import Build

    resolved = resolve_compressor_spec(cspec)
    chash = store.add_config(resolved)
    cid = resolved.get("compressor_id", "pqe")
    build_id = store.add_build(Build(backend="unavailable", compressor_id=cid))
    err = "".join(traceback.format_exception(exc))
    name = cspec.get("name") or (f"pressio:{cid}" if "pressio" in cspec else cspec.get("preset", "pqe"))
    for eb_mode, eb_value, _, _ in axes:
        for rep in range(repeats):
            key = dict(experiment_id=exp_id, field_sha256=fsha, config_hash=chash, build_id=build_id,
                       scope="end_to_end", eb_mode=eb_mode, eb_value=eb_value, repeat=rep)
            if not store.has_ok_run(**key):
                store.add_run(**key, eb_abs=-1.0, status="error", error=err, metrics={"info:compressor": name})


def _now() -> str:
    from fpcbench.provenance.store import utcnow

    return utcnow()


__all__ = ["Execution", "Experiment", "run_experiment", "search_bound_for_psnr", "psnr_to_abs_sz3"]
