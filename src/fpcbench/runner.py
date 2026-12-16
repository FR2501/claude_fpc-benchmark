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

import math
import multiprocessing
import os
import shlex
import sys
import tempfile
import time
import traceback
from collections import OrderedDict
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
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
from fpcbench.parallel import Execution, available_cpus, patched_environ, physical_core_cpus, worker_env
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


def _worker_init(ctx: _Context, execution: Execution, cpu_queue) -> None:
    cpu = -1
    if cpu_queue is not None:
        cpu = cpu_queue.get()
        os.sched_setaffinity(0, {cpu})
    _W.update(ctx=ctx, fields=OrderedDict(), comps={}, exec_metrics={
        "exec:workers": execution.workers,
        "exec:threads_per_worker": execution.threads_per_worker or 0,
        "exec:cpu": cpu,
    })


def _worker_field(sha: str) -> np.ndarray:
    cache: OrderedDict = _W["fields"]
    if sha in cache:
        cache.move_to_end(sha)
        return cache[sha]
    # Copy-on-write map of the parent's .npy: pages are shared between workers
    # through the page cache, and the array is writable for compressors that
    # insist on it (writes stay private and never reach the file).
    x = np.load(_W["ctx"].field_paths[sha], mmap_mode="c")
    np.add.reduce(x, axis=None)  # touch every page now, not inside a timed iteration
    cache[sha] = x
    while len(cache) > 2:
        cache.popitem(last=False)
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


def _worker_run(task: _Task) -> tuple[dict[str, Any], str]:
    comp, stats_comp = _worker_comp(task.comp)
    return _execute(task, _worker_field(task.field), comp, stats_comp, _W["ctx"], _W["exec_metrics"])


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
    n_reused = 0
    pool = _Pool(exp, store, execution, scratch_dir, log) if execution.parallel else None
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
                    log(f"{ds.name} {cspec.get('name') or cspec}: UNAVAILABLE {e!r}")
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
                                n_reused += 1
                                log(f"{label}: reused run {src_id[:8]}"
                                    + ("" if tmatch else " (results only, timings not comparable)"))
                                continue
                        tasks.append(_Task(
                            field=fsha, comp=ci, eb_mode=eb_mode, eb_value=eb_value, eb=eb, ts=ts, rep=rep,
                            vrange=vrange, key=key, label=label, cache=ckeys,
                        ))
                if not tasks:
                    continue
                if pool is not None:
                    pool.add_field(fsha, x)
                    pool.submit(ci, chash, tasks)
                    pool.drain(block=False)
                    continue
                ctx = _Context(exp.compressors, exp.backend, exp.stage_stats, exp.timing_iterations,
                               exp.warmup, {ci: chash}, {})
                stats_comp = _make_stats(cspec, exp.backend, exp.stage_stats)
                serial = {"exec:workers": 1, "exec:threads_per_worker": execution.threads_per_worker or 0,
                          "exec:cpu": -1}
                for task in tasks:
                    row, msg = _execute(task, x, comp, stats_comp, ctx, serial)
                    _record(store, task, row)
                    log(msg)
            del x
        if pool is not None:
            pool.drain(block=True)
    finally:
        if pool is not None:
            pool.close()
    if n_reused:
        log(f"{n_reused} run(s) reused from earlier experiments (--no-cache to recompute)")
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


class _Pool:
    """Worker processes; the parent is the only writer to the store."""

    def __init__(self, exp: Experiment, store: ProvenanceStore, execution: Execution,
                 scratch_dir: str | Path | None, log):
        self.store, self.log, self.execution = store, log, execution
        base = Path(scratch_dir or os.environ.get("FPCBENCH_SCRATCH") or store.path.resolve().parent)
        base.mkdir(parents=True, exist_ok=True)
        # Not /tmp: it is often tmpfs (RAM) and fields can be large.
        self.tmp = tempfile.TemporaryDirectory(prefix=".fpcbench-fields-", dir=base)
        self.ctx = _Context(exp.compressors, exp.backend, exp.stage_stats, exp.timing_iterations,
                            exp.warmup, {}, {})
        self.executor = None
        self.pending: dict[Future, _Task] = {}
        self.done = self.total = 0

    def _start(self) -> None:
        mp = multiprocessing.get_context("spawn")  # fresh interpreters: thread env vars apply at import
        cpu_queue = None
        if self.execution.pin:
            cpus = physical_core_cpus()
            if self.execution.workers > len(cpus):
                cpus = available_cpus()
            cpu_queue = mp.Queue()
            for i in range(self.execution.workers):
                cpu_queue.put(cpus[i % len(cpus)])
        with patched_environ(worker_env(self.execution.threads_per_worker)):
            self.executor = ProcessPoolExecutor(
                max_workers=self.execution.workers, mp_context=mp, initializer=_worker_init,
                initargs=(self.ctx, self.execution, cpu_queue),
            )
            # Spawn every worker now, while the environment is patched.
            list(self.executor.map(_noop, range(self.execution.workers)))

    def add_field(self, sha: str, x: np.ndarray) -> None:
        if sha not in self.ctx.field_paths:
            path = Path(self.tmp.name) / f"{sha}.npy"
            np.save(path, x, allow_pickle=False)
            self.ctx.field_paths[sha] = str(path)

    def submit(self, ci: int, chash: str, tasks: list[_Task]) -> None:
        self.ctx.config_hashes[ci] = chash
        if self.executor is None:
            # Workers get the context at start; it holds every field/config seen
            # so far, later ones are passed with the task (see _worker_run_with).
            self._start()
        for t in tasks:
            fut = self.executor.submit(_worker_run_with, t, self.ctx.field_paths[t.field], chash)
            self.pending[fut] = t
        self.total += len(tasks)

    def drain(self, *, block: bool) -> None:
        if not self.pending:
            return
        futs = list(self.pending)
        done = as_completed(futs) if block else [f for f in futs if f.done()]
        for fut in done:  # written as they finish, so an interrupted run can be resumed
            task = self.pending.pop(fut)
            try:
                row, msg = fut.result()
            except Exception as e:  # worker died (e.g. a segfaulting compressor); resume retries
                row = dict(**task.key, eb_abs=-1.0, status="error", started_at=_now(),
                           error="".join(traceback.format_exception(e)), metrics={
                               "exec:workers": self.execution.workers,
                               "exec:threads_per_worker": self.execution.threads_per_worker or 0})
                msg = f"{task.label}: WORKER FAILED {e!r}"
            _record(self.store, task, row)
            self.done += 1
            self.log(f"[{self.done}/{self.total}] {msg}")

    def close(self) -> None:
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=True)
        self.tmp.cleanup()


def _noop(_: int) -> None:
    return None


def _worker_run_with(task: _Task, field_path: str, chash: str) -> tuple[dict[str, Any], str]:
    ctx: _Context = _W["ctx"]
    ctx.field_paths.setdefault(task.field, field_path)
    ctx.config_hashes.setdefault(task.comp, chash)
    return _worker_run(task)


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
