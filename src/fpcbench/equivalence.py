"""E6: empirical check of "PQE with a grid-aligned predictor = direct
quantization followed by a lossless integer transform".

Claim (exact arithmetic, no bin limit): with bin width ``D = 2 eb``, direct
codes ``k = round(x / D)`` and a closed-loop predictor with integer weights
(Lorenzo of any order and dimension), the pipeline reconstructs ``D k`` at
every point, and its codes are ``r = (I - W) k``, the integer Lorenzo
difference of ``k``.

The check runs the framework's own PQ loop (the code the benchmark measures),
once with the zero predictor (which *is* direct quantization) and once per
grid-aligned arm, and compares. Every disagreement is attributed to one of:

* **outliers**: bin limit or the dtype bound check; the value is stored exactly
  (off the grid), so its neighbours' predictions leave the grid too.
* **lattice drift**: the prediction is a floating-point sum of reconstructed
  values, each rounded (to float64 in ``p + D r``, then to the field dtype).
  Those rounding errors do not stay local: the next prediction reads them, so
  the offset of the arm's effective lattice from ``D Z`` is the rounding noise
  integrated by ``(I - W)^-1`` (a cumulative sum per axis for Lorenzo-1, a
  double one for Lorenzo-2). While the drift is far below ``D/2`` it only
  changes last bits (``ulp-only``); once it reaches ``D/2`` somewhere, points
  are reconstructed in the neighbouring cell (``flips``, still within the
  bound) and their codes and those of their stencil successors differ from
  ``(I - W) k``.

``codes_ne_Dk`` is the theorem's statement checked literally: codes against
the integer Lorenzo difference of the direct codes.
"""

from __future__ import annotations

import csv
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from fpcbench.errorbound import ErrorBound
from fpcbench.pqe import OUTLIER, PQEPipeline
from fpcbench.pqe.types import Field, StageContext


def lorenzo_difference(k: np.ndarray, order: int) -> np.ndarray:
    """``prod_d (1 - S_d)^order k`` with zeros outside the array (the loop's
    boundary convention): the integer transform a Lorenzo arm applies to ``k``."""
    d = k.astype(np.int64)
    for ax in range(d.ndim):
        for _ in range(order):
            d = np.diff(d, axis=ax, prepend=0)
    return d


@dataclass
class ArmResult:
    field: str
    dtype: str
    points: int
    bound: str
    eb_abs: float
    arm: str
    #: eb over the ulp of the largest |x|: below ~1 the dtype cannot hold the grid
    eb_over_ulp: float
    exact_ties: int
    outliers_zero: int
    #: of those, beyond the bin limit (the rest fail the bound check after rounding to the dtype)
    outliers_zero_bin_limit: int
    outliers_arm: int
    recon_bit_identical: int
    recon_ulp_only: int
    #: max |recon_arm - recon_zero| over non-outlier points, in units of D, modulo D
    max_drift: float
    grid_flips: int
    flips_near_tie: int
    codes_ne_Dk: int
    bound_violations: int


def _loop_run(pipe: PQEPipeline, x: np.ndarray, eb_abs: float) -> tuple[np.ndarray, np.ndarray]:
    ctx = StageContext(shape=x.shape, dtype=x.dtype, eb_abs=eb_abs)
    q = pipe.loop.forward(Field(data=x), ctx)
    return q.codes, pipe.loop.last_reconstruction


def check_field(x: np.ndarray, eb: ErrorBound, arms: dict[str, dict[str, Any]], *, field: str = "",
                bins: int = 2**24) -> list[ArmResult]:
    """Compare every arm against the zero predictor on one field and bound.

    ``arms`` maps a label to a predictor spec (``{"type": "lorenzo", "order": 2}``).
    """
    x = np.ascontiguousarray(x)
    eb_abs = eb.to_abs(x)
    delta = 2.0 * eb_abs
    radius = bins // 2

    def pipe(pred):
        return PQEPipeline({"predictor": pred, "quantizer": {"type": "linear", "bins": bins},
                            "traversal": {"type": "hyperplane"}, "coder": {"type": "fixed"},
                            "lossless": {"type": "none"}})

    codes_z, recon_z = _loop_run(pipe({"type": "zero"}), x, eb_abs)
    out_z = codes_z == OUTLIER
    k = codes_z.astype(np.int64) - radius
    x64 = x.astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = x64 / delta
        tie_dist = np.abs(np.abs(t - np.rint(t)) - 0.5)  # 0 = exactly on a rounding tie
    with np.errstate(invalid="ignore"):
        beyond = np.abs(np.rint(x.astype(np.float64) / delta)) >= radius
    bin_out = int(np.count_nonzero(out_z & np.isfinite(x) & beyond))
    exact_ties = int(np.count_nonzero((tie_dist == 0) & ~out_z))
    finite = np.isfinite(x64)
    amax = float(np.abs(x64[finite]).max()) if finite.any() else 0.0
    eb_over_ulp = eb_abs / float(np.spacing(x.dtype.type(amax))) if amax > 0 else math.inf

    results = []
    for label, pred in arms.items():
        p = pipe(pred)
        order = int(p.loop.predictor.cfg.order) if hasattr(p.loop.predictor.cfg, "order") else 1
        codes_a, recon_a = _loop_run(p, x, eb_abs)
        out_a = codes_a == OUTLIER
        any_out = out_z | out_a
        same = (recon_a == recon_z) | (np.isnan(recon_a) & np.isnan(recon_z))
        both_finite = np.isfinite(recon_a) & np.isfinite(recon_z)
        valid = ~any_out & both_finite
        diff = recon_a.astype(np.float64)[valid] - recon_z.astype(np.float64)[valid]
        cells = np.rint(diff / delta)
        drift = np.abs(diff - cells * delta) / delta
        flips = np.zeros(x.shape, dtype=bool)
        flips[valid] = cells != 0
        ulp_only = valid & ~same & ~flips
        near = flips & (tie_dist < 1e-6)
        r_a = codes_a.astype(np.int64) - radius
        dk = lorenzo_difference(np.where(out_z, 0, k), order)
        ne_dk = ~out_a & (r_a != dk)
        with np.errstate(invalid="ignore"):
            viol = finite & ~(np.abs(recon_a.astype(np.float64) - x64) <= eb_abs)
        results.append(ArmResult(
            field=field, dtype=str(x.dtype), points=int(x.size), bound=f"{eb.mode}={eb.value:g}", eb_abs=eb_abs,
            arm=label, eb_over_ulp=eb_over_ulp, exact_ties=exact_ties,
            outliers_zero=int(out_z.sum()), outliers_zero_bin_limit=bin_out, outliers_arm=int(out_a.sum()),
            recon_bit_identical=int(same.sum()), recon_ulp_only=int(ulp_only.sum()),
            max_drift=float(drift.max()) if drift.size else 0.0,
            grid_flips=int(flips.sum()), flips_near_tie=int(near.sum()),
            codes_ne_Dk=int(ne_dk.sum()), bound_violations=int(viol.sum()),
        ))
    return results


# ------------------------------------------------------------------ experiment driver

def arms_from_experiment(compressors: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Grid-aligned arms named in the experiment's compressors (zero is the reference)."""
    arms: dict[str, dict[str, Any]] = {}
    for c in compressors:
        pred = (c.get("pqe") or {}).get("predictor", {"type": "lorenzo"})
        if pred.get("type") == "zero":
            continue
        label = c.get("name", str(pred)).split(" | ")[0]
        arms.setdefault(label, pred)
    return arms


def run(experiment_yaml: Path, out: Path, *, allow_dirty: bool = False, log=print) -> list[Path]:
    """Run E6 over the experiment's datasets and bounds; write CSV + summary.md."""
    from fpcbench.data import load
    from fpcbench.hashing import sha256_array, sha256_file
    from fpcbench.provenance import capture_code_version
    from fpcbench.runner import Experiment

    exp = Experiment.from_yaml(experiment_yaml.read_text())
    code = capture_code_version(allow_dirty=allow_dirty)
    arms = arms_from_experiment(exp.compressors)
    bins = 2**24
    for c in exp.compressors:
        q = (c.get("pqe") or {}).get("quantizer")
        if q:
            bins = int(q.get("bins", bins))
    rows: list[ArmResult] = []
    prov: list[str] = []
    for ds in exp.datasets:
        if ds.path:
            sha = sha256_file(ds.path)
            if ds.ref and ds.expected_sha256 and ds.expected_sha256 != sha:
                raise RuntimeError(f"{ds.ref}: file sha256 {sha} != recorded {ds.expected_sha256}")
            if ds.ref and not ds.expected_sha256:
                log(f"WARNING {ds.ref}: no recorded checksum")
        x = load(ds)
        prov.append(f"- `{ds.name}` {ds.locator} {x.dtype}{list(x.shape)} sha256 `{sha256_array(x)[:16]}`")
        for sweep in exp.error_bounds:
            for eb in sweep.bounds():
                res = check_field(x, eb, arms, field=ds.name, bins=bins)
                for r in res:
                    log(f"{r.field} {r.bound} {r.arm}: identical {r.recon_bit_identical}/{r.points} "
                        f"flips {r.grid_flips} outliers {r.outliers_arm} codes!=Dk {r.codes_ne_Dk}")
                rows.extend(res)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "equivalence.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()))
        w.writeheader()
        for r in rows:
            w.writerow(asdict(r))
    md = out / "summary.md"
    md.write_text(summary(exp.name, rows, code, prov))
    return [csv_path, md]


def _pct(a: int, n: int) -> str:
    if a == 0:
        return "0"
    p = 100.0 * a / n
    return f"{a} ({p:.2g}%)"


def summary(name: str, rows: list[ArmResult], code, prov: list[str]) -> str:
    lines = [
        f"# {name}",
        "",
        f"- code: `{code.git_commit[:12]}`{' (dirty)' if code.is_dirty else ''}",
        "- fields:", *prov, "",
        "PQE with a grid-aligned predictor vs. direct quantization (zero predictor), same linear "
        "quantizer and bins. `identical`: reconstructions bit-identical. `ulp-only`: same lattice cell, "
        "different last bits. `drift`: largest offset of the arm's effective lattice from the "
        "direct one, in units of D = 2 eb (theory: 0). `flips`: reconstructed in a neighbouring cell "
        "(how many of them have x/D within 1e-6 of a rounding tie). `!=Dk`: codes that differ from the "
        "integer Lorenzo difference of the direct codes. `eb/ulp`: bound over the ulp of max|x| "
        "(below ~1 the dtype cannot hold the grid). Outliers of the zero arm: total (beyond the bin limit; "
        "the rest are points within an ulp of a cell edge whose dtype-rounded reconstruction exceeds eb). `ties`: x/D exactly on a tie.",
        "",
        "| field | dtype | bound | arm | eb/ulp | outliers zero (bin limit) / arm | identical | ulp-only | drift "
        "| flips (near tie) | !=Dk | ties | viol |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        n = r.points
        lines.append(
            f"| {r.field} | {r.dtype} | {r.bound} | {r.arm} | {r.eb_over_ulp:.3g} "
            f"| {_pct(r.outliers_zero, n)} ({r.outliers_zero_bin_limit}) / {_pct(r.outliers_arm, n)} "
            f"| {100.0 * r.recon_bit_identical / n:.4g}% | {_pct(r.recon_ulp_only, n)} "
            f"| {r.max_drift:.2g} | {_pct(r.grid_flips, n)} ({r.flips_near_tie}) | {_pct(r.codes_ne_Dk, n)} "
            f"| {r.exact_ties} | {r.bound_violations} |"
        )
    tot = len(rows)
    exact = sum(r.codes_ne_Dk == 0 and r.outliers_arm == 0 and r.outliers_zero == 0 for r in rows)
    lines += [
        "",
        f"Rows where codes equal D k exactly (no outliers, no flips): {exact}/{tot}. "
        f"Bound violations: {sum(r.bound_violations for r in rows)}.",
        "",
    ]
    return "\n".join(lines)
