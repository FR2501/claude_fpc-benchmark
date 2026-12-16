"""L2/PSNR-targeted quantization: RDOQ vs. the uniform quantizer.

Usage: python experiments/l2_quantizer/run.py [--data-dir DIR] [--out DIR] [--quick]

Real fields come from the xarray tutorial data (NCEP air temperature,
ERA-Interim winds), fetched from raw.githubusercontent.com and checked by
SHA-256. SDRBench hosts were not reachable from the sandbox this was written
in; pass --sdrbench FILE:SHAPE to add raw float32 fields.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
import urllib.request
from pathlib import Path

import numpy as np

from fpcbench import ErrorBound
from fpcbench.data import synthetic
from fpcbench.errorbound import field_value_range
from fpcbench.pqe import PQEPipeline
from fpcbench.pqe.l2 import HIGH_RATE_LAMBDA, ErrorStats, calibrate, mse_from_psnr, sz3_abs_from_psnr

XARRAY = "https://raw.githubusercontent.com/pydata/xarray-data/master/"
FILES = {
    "air_temperature.nc": "c606b89c35970a2983b914b76df4adbb409003ef34aa7cfd7f582e41f307482b",
    "eraint_uvz.nc": "8f4cd0f75418a8e8f8f957c3b007f49e68a58d1bdd0e028adeeb057889f635d2",
}


def fetch(name: str, data_dir: Path) -> Path:
    p = data_dir / name
    if not p.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(XARRAY + name, p)
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    if h != FILES[name]:
        raise ValueError(f"{p}: sha256 {h} != {FILES[name]}")
    return p


def nc_var(path: Path, var: str) -> np.ndarray:
    from scipy.io import netcdf_file

    with netcdf_file(path, "r", mmap=False) as f:
        v = f.variables[var]
        x = v.data.astype(np.float64)
        x = x * float(getattr(v, "scale_factor", 1.0)) + float(getattr(v, "add_offset", 0.0))
    return x.astype(np.float32)


def fields(data_dir: Path, quick: bool, extra: list[str]) -> dict[str, np.ndarray]:
    out = {
        "synthetic-smooth-96^3": synthetic("smooth", (96, 96, 96), seed=0),
        "synthetic-smooth+noise-96^3": (
            synthetic("smooth", (96, 96, 96), seed=1) + 0.002 * synthetic("noise", (96, 96, 96), seed=2)
        ).astype(np.float32),
    }
    air = nc_var(fetch("air_temperature.nc", data_dir), "air")  # (2920, 25, 53), packed 0.01 K
    out["ncep-air-730x25x53"] = np.ascontiguousarray(air[:730])
    u = nc_var(fetch("eraint_uvz.nc", data_dir), "u")  # (2, 3, 241, 480)
    out["era-interim-u-6x241x480"] = np.ascontiguousarray(u.reshape(6, 241, 480))
    for spec in extra:
        path, shape = spec.split(":")
        shp = tuple(int(s) for s in shape.split("x"))
        out[Path(path).name] = np.fromfile(path, dtype="<f4").reshape(shp)
    if quick:
        out = {k: v[tuple(slice(0, min(n, 48)) for n in v.shape)].copy() for k, v in out.items()}
    return out


METHODS = {
    "linear": {"type": "linear"},
    "rdoq-0.5": {"type": "rdoq", "lambda_scale": 0.5 * HIGH_RATE_LAMBDA},
    "rdoq-1": {"type": "rdoq", "lambda_scale": HIGH_RATE_LAMBDA},
    "rdoq-2": {"type": "rdoq", "lambda_scale": 2 * HIGH_RATE_LAMBDA},
    "rdoq-1-cap1": {"type": "rdoq", "lambda_scale": HIGH_RATE_LAMBDA, "linf_cap": 1.0},
}


def runner(x: np.ndarray, qspec: dict, predictor: str = "lorenzo"):
    st = ErrorStats()
    p = PQEPipeline({"predictor": {"type": predictor}, "quantizer": qspec}, hooks=[st])

    def run(w: float) -> dict:
        t = time.perf_counter()
        enc = p.compress(x, ErrorBound("abs", w / 2))
        dt = time.perf_counter() - t
        return {"w": w, "mse": st.mse, "psnr": st.psnr, "max_abs": st.max_abs,
                "bits": 8.0 * enc.nbytes / x.size, "seconds": dt}

    return run


def _mse_bits(r: dict) -> tuple[float, float]:
    return r["mse"], r["bits"]


def bd_rate(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    """Bjontegaard delta rate (%) of curve b vs. a; points are (psnr, bits)."""
    pa, ra = np.array(a).T
    pb, rb = np.array(b).T
    lo, hi = max(pa.min(), pb.min()), min(pa.max(), pb.max())
    if hi <= lo:
        return math.nan
    fa = np.polyfit(pa, np.log(ra), 3)
    fb = np.polyfit(pb, np.log(rb), 3)
    ia = np.polyval(np.polyint(fa), hi) - np.polyval(np.polyint(fa), lo)
    ib = np.polyval(np.polyint(fb), hi) - np.polyval(np.polyint(fb), lo)
    return 100.0 * (math.exp((ib - ia) / (hi - lo)) - 1.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/xarray-tutorial"))
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--predictor", default="lorenzo", help="lorenzo (default) or zero (direct quantization)")
    ap.add_argument("--only", help="run just this field (results go to OUT/<field>/)")
    ap.add_argument("--sdrbench", action="append", default=[], help="FILE:NXxNYxNZ raw little-endian float32")
    args = ap.parse_args()
    all_fields = fields(args.data_dir, args.quick, args.sdrbench)
    if args.only:
        all_fields = {args.only: all_fields[args.only]}
        args.out = args.out / args.only
    args.out.mkdir(parents=True, exist_ok=True)
    targets = [30.0, 40.0, 50.0, 60.0, 70.0]
    sweep_rows, target_rows, bd = [], [], {}
    for fname, x in all_fields.items():
        vr = field_value_range(x)
        print(f"== {fname} {x.shape} range={vr:.4g}", flush=True)
        curves = {}
        for mname, q in METHODS.items():
            run = runner(x, q, args.predictor)
            pts = []
            # RD sweep over the step, relative to the value range
            for rel_w in np.geomspace(2e-4, 0.2, 13):
                r = run(rel_w * vr)
                sweep_rows.append({"field": fname, "method": mname, **r})
                pts.append((r["psnr"], r["bits"]))
            curves[mname] = pts
            for P in targets:
                tm = mse_from_psnr(P, vr)
                if mname == "linear":  # SZ3 conversion: no search
                    r = run(2 * sz3_abs_from_psnr(P, vr))
                    target_rows.append({"field": fname, "target_psnr": P, "method": "linear-sz3conv",
                                        "evals": 1, **r})
                w0 = 2 * sz3_abs_from_psnr(P, vr)
                w, _, _, ev = calibrate(lambda w, run=run: _mse_bits(run(w)), tm, w0)
                r = run(w)
                target_rows.append({"field": fname, "target_psnr": P, "method": mname + "-calibrated",
                                    "evals": ev, **r})
            print(f"   {mname} done", flush=True)
        for mname in METHODS:
            if mname != "linear":
                # Restrict to bit rates >= 0.05 to keep the cubic fit meaningful
                a = [p for p in curves["linear"] if p[1] >= 0.05 and math.isfinite(p[0])]
                b = [p for p in curves[mname] if p[1] >= 0.05 and math.isfinite(p[0])]
                bd[f"{fname}|{mname}"] = bd_rate(a, b)
    for name, rows in (("sweep.csv", sweep_rows), ("targets.csv", target_rows)):
        with open(args.out / name, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    (args.out / "bd_rate.json").write_text(json.dumps(bd, indent=2))
    print(json.dumps(bd, indent=2))


if __name__ == "__main__":
    main()
