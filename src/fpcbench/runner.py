"""Experiment runner: expands datasets x compressors x bounds x repeats into runs.

Minimal version 1: single process, one store, raw/synthetic inputs, end-to-end
runs plus closed-loop stage statistics for PQE pipelines. Substage sweeps on
cached QuantCodes/Bitstream come later.
"""

from __future__ import annotations

import shlex
import sys
import time
import traceback
from typing import Any, Literal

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


class EnvironmentSettings(BaseModel):
    """Recorded, never hashed into configs."""

    model_config = ConfigDict(frozen=True, extra="allow")
    threads: int | None = None


class Experiment(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    datasets: list[DatasetSpec]
    error_bounds: list[BoundSweep]
    compressors: list[dict[str, Any]]
    repeats: int = PydField(1, ge=1)
    timing_iterations: int = PydField(1, ge=1, description="timed iterations per run, after one warm-up")
    stage_stats: bool = True
    backend: str = "reference"
    environment: EnvironmentSettings = EnvironmentSettings()

    @classmethod
    def from_yaml(cls, text: str) -> "Experiment":
        return cls.model_validate(yaml.safe_load(text))

    def resolved(self) -> dict[str, Any]:
        """Hashable form: compressor specs resolved to full configs. Environment settings excluded."""
        d = self.model_dump(mode="python", exclude={"environment"})
        d["compressors"] = [resolve_compressor_spec(c) for c in self.compressors]
        return d


def _timed(fn, iterations: int) -> tuple[Any, list[int]]:
    samples = []
    result = None
    for _ in range(iterations + 1):  # iteration 0 is the warm-up
        t0 = time.perf_counter_ns()
        result = fn()
        samples.append(time.perf_counter_ns() - t0)
    return result, samples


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
        x = load(ds)
        src = store.add_source_file(ds.path, dataset=ds.dataset, origin_url=ds.origin_url) if ds.path else None
        fsha = store.add_field(x, name=ds.name, locator=ds.locator, source_sha256=src)
        finite = x[np.isfinite(x)]
        vrange = float(finite.max().astype(np.float64) - finite.min().astype(np.float64)) if finite.size else 0.0

        for cspec in exp.compressors:
            comp = make_compressor(cspec, **({} if "pressio" in cspec else {"backend": exp.backend}))
            chash = store.add_compressor_config(comp)
            build_id = store.add_build(build_for(comp))
            stats_comp = None
            if exp.stage_stats and "pressio" not in cspec:
                from fpcbench.pqe import PQStats

                stats = PQStats()
                stats_comp = (make_compressor(cspec, backend=exp.backend, hooks=[stats]), stats)

            for sweep in exp.error_bounds:
                for eb in sweep.bounds():
                    eb_abs = eb.value if eb.mode == "pw_rel" else eb.to_abs(value_range=vrange)
                    passed = eb if eb.mode == "pw_rel" else ErrorBound("abs", eb_abs)
                    for rep in range(exp.repeats):
                        key = dict(
                            experiment_id=exp_id, field_sha256=fsha, config_hash=chash, build_id=build_id,
                            scope="end_to_end", eb_mode=eb.mode, eb_value=eb.value, repeat=rep,
                        )
                        if store.has_ok_run(**key):
                            continue
                        started = _now()
                        try:
                            enc, t_c = _timed(lambda: comp.compress(x, passed), exp.timing_iterations)
                            y, t_d = _timed(lambda: comp.decompress(enc), exp.timing_iterations)
                            y = np.asarray(y).reshape(x.shape)
                            metrics: dict[str, Any] = {}
                            metrics.update(size_metrics(x, enc.nbytes))
                            metrics.update(error_metrics(x, y))
                            metrics.update({f"size:{k}": v for k, v in enc.sections.items()})
                            nviol = bound_violations(x, y, eb, eb_abs)
                            metrics["error:bound_violations"] = nviol
                            if stats_comp is not None and rep == 0:
                                stats_comp[0].compress(x, passed)
                                metrics.update(stats_comp[1].metrics())
                            store.add_run(
                                **key, eb_abs=eb_abs, status="ok" if nviol == 0 else "bound_violated",
                                compressed_bytes=enc.nbytes, compressed_sha256=sha256_bytes(enc.payload),
                                output_sha256=sha256_array(y), started_at=started,
                                timings={"compress": t_c, "decompress": t_d}, metrics=metrics,
                            )
                            log(
                                f"{ds.name} {comp.name} {eb.mode}={eb.value:g} rep={rep}: "
                                f"CR={metrics['size:compression_ratio']:.2f} "
                                f"PSNR={metrics['error:psnr']:.1f} viol={nviol}"
                            )
                        except Exception as e:  # recorded, experiment continues
                            store.add_run(
                                **key, eb_abs=eb_abs, status="error", started_at=started,
                                error="".join(traceback.format_exception(e)),
                            )
                            log(f"{ds.name} {comp.name} {eb.mode}={eb.value:g} rep={rep}: ERROR {e!r}")
    store.finish_experiment(exp_id)
    return exp_id


def _now() -> str:
    from fpcbench.provenance.store import utcnow

    return utcnow()
