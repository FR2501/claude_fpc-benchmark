"""Experiment runner: expands datasets x compressors x bounds x repeats into runs.

Single process, one store. Two kinds of bound axes:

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
import shlex
import sys
import time
import traceback
from typing import Any, Callable, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field as PydField

from fpcbench.data import DatasetSpec, load
from fpcbench.errorbound import ErrorBound
from fpcbench.factory import make_compressor, resolve_compressor_spec
from fpcbench.hashing import config_hash, sha256_array, sha256_bytes
from fpcbench.metrics import bound_violations, error_metrics, size_metrics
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
    environment: EnvironmentSettings = EnvironmentSettings()
    report: dict[str, Any] = PydField(default_factory=dict, description="hints for `fpcbench report`; not hashed")

    @classmethod
    def from_yaml(cls, text: str) -> "Experiment":
        return cls.model_validate(yaml.safe_load(text))

    def resolved(self) -> dict[str, Any]:
        """Hashable form: compressor specs resolved to full configs. Environment
        settings, report hints and machine-local paths of catalog fields excluded."""
        d = self.model_dump(mode="python", exclude={"environment", "report", "description"})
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


def run_experiment(
    exp: Experiment,
    store: ProvenanceStore,
    *,
    spec_yaml: str | None = None,
    allow_dirty: bool = False,
    resume: str | None = None,
    repo: str | None = None,
    pip_freeze: bool = True,
    log=print,
) -> str:
    """Run (or resume) an experiment and return its id."""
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

        # (eb_mode, eb_value, requested ErrorBound or None, TargetSweep or None)
        axes: list[tuple[str, float, ErrorBound | None, TargetSweep | None]] = []
        for sweep in exp.error_bounds:
            for eb in sweep.bounds():
                axes.append((eb.mode, eb.value, eb, None))
        for ts in exp.targets:
            for t in ts.targets():
                axes.append((ts.eb_mode, t, None, ts))

        for cspec in exp.compressors:
            try:
                comp = make_compressor(cspec, **({} if "pressio" in cspec else {"backend": exp.backend}))
            except Exception as e:  # e.g. LibPressio or a plugin missing: record, continue
                _record_unavailable(store, exp_id, fsha, cspec, axes, exp.repeats, e)
                log(f"{ds.name} {cspec.get('name') or cspec}: UNAVAILABLE {e!r}")
                continue
            chash = store.add_compressor_config(comp)
            build_id = store.add_build(build_for(comp))
            stats_comp = None
            if exp.stage_stats and "pressio" not in cspec:
                from fpcbench.pqe import PQStats

                stats = PQStats()
                stats_comp = (make_compressor(cspec, backend=exp.backend, hooks=[stats]), stats)

            for eb_mode, eb_value, eb, ts in axes:
                for rep in range(exp.repeats):
                    key = dict(
                        experiment_id=exp_id, field_sha256=fsha, config_hash=chash, build_id=build_id,
                        scope="end_to_end", eb_mode=eb_mode, eb_value=eb_value, repeat=rep,
                    )
                    if store.has_ok_run(**key):
                        continue
                    started = _now()
                    eb_abs = math.nan
                    label = f"{ds.name} {comp.name} {eb_mode}={eb_value:g} rep={rep}"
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
                        enc, t_c = _timed(lambda: comp.compress(x, passed), exp.timing_iterations, exp.warmup)
                        y, t_d = _timed(lambda: comp.decompress(enc), exp.timing_iterations, exp.warmup)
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
                        if stats_comp is not None and rep == 0:
                            stats_comp[0].compress(x, passed)
                            metrics.update(stats_comp[1].metrics())
                        store.add_run(
                            **key, eb_abs=eb_abs, status=status,
                            compressed_bytes=enc.nbytes, compressed_sha256=sha256_bytes(enc.payload),
                            output_sha256=sha256_array(y), started_at=started,
                            timings={"compress": t_c, "decompress": t_d}, metrics=metrics,
                        )
                        log(
                            f"{label}: CR={metrics['size:compression_ratio']:.2f} "
                            f"PSNR={metrics['error:psnr']:.1f} viol={nviol}"
                            + (f" status={status}" if status != "ok" else "")
                        )
                    except Exception as e:  # recorded, experiment continues
                        store.add_run(
                            **key, eb_abs=eb_abs if math.isfinite(eb_abs) else -1.0, status="error",
                            started_at=started, error="".join(traceback.format_exception(e)),
                            metrics={"info:compressor": comp.name},
                        )
                        log(f"{label}: ERROR {e!r}")
    store.finish_experiment(exp_id)
    return exp_id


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


__all__ = ["Experiment", "run_experiment", "search_bound_for_psnr", "psnr_to_abs_sz3"]
