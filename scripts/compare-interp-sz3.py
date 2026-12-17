#!/usr/bin/env python3
"""Compare the native interpolation pipeline with the SZ3 command-line tool.

Runs SZ3 restricted to interpolation (ALGO_INTERP: no tuning, no Lorenzo) and
the native PQE pipeline with the same settings (interp predictor,
interpolation traversal, interp_levelwise bounds, linear quantizer with 65536
bins, Huffman, zstd) on the same float32 fields and bounds, and reports

* size ratio (native / SZ3) of the compressed outputs,
* how many reconstructed values are bit-identical, and how many differ by more
  than half the finest bin (a different quantization code, from SZ3 predicting
  in float32 and the reference backend in float64),
* max error over the bound for both.

Needs an ``sz3`` binary (SZ3 >= 3.2; ``spack load sz3`` or a CMake build of
https://github.com/szcompressor/SZ3, target ``sz3``). Fields: ``synthetic``
(smooth 2-D and 3-D fields) and any catalog refs (``xarray:ncep-air/air``,
``sdrbench:Miranda/density``, ...).

    scripts/compare-interp-sz3.py --sz3 $(command -v sz3) synthetic xarray:ncep-air/air
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from fpcbench.data import DatasetSpec, load, synthetic
from fpcbench.errorbound import ErrorBound
from fpcbench.pqe import PQEPipeline


def native(method: str, direction: int, alpha: float, beta: float, precision: str) -> PQEPipeline:
    return PQEPipeline({
        "predictor": {"type": "interp", "method": method, "precision": precision},
        "traversal": {"type": "interpolation", "direction": direction, "code_order": "traversal"},
        "bound_policy": {"type": "interp_levelwise", "alpha": alpha, "beta": beta},
        "quantizer": {"type": "linear", "bins": 65536},
        "coder": {"type": "huffman"},
        "lossless": {"type": "zstd", "level": 3},
    })


def run_sz3(sz3: str, x: np.ndarray, eb: float, method: str, direction: int, alpha: float, beta: float, tmp: Path):
    raw, cmp_, out, cfg = (tmp / n for n in ("in.f32", "c.sz3", "out.f32", "sz3.config"))
    x.astype("<f4").tofile(raw)
    cfg.write_text(
        "[GlobalSettings]\nCmprAlgo = ALGO_INTERP\nErrorBoundMode = ABS\n"
        f"AbsErrorBound = {eb!r}\n[AlgoSettings]\n"
        f"InterpolationAlgo = INTERP_ALGO_{method.upper()}\nInterpolationDirection = {direction}\n"
        f"InterpolationAlpha = {alpha!r}\nInterpolationBeta = {beta!r}\nQuantizationBinTotal = 65536\n"
    )
    dims = [str(n) for n in reversed(x.shape)]  # SZ3: fastest dimension first
    subprocess.run([sz3, "-f", "-i", str(raw), "-z", str(cmp_), "-o", str(out), f"-{x.ndim}", *dims,
                    "-c", str(cfg), "-M", "ABS", repr(eb)], check=True, capture_output=True)
    return cmp_.stat().st_size, np.fromfile(out, dtype="<f4").reshape(x.shape)


def fields(names: list[str]):
    for n in names:
        if n == "synthetic":
            yield "synthetic smooth 300x400", synthetic("smooth", (300, 400), seed=1)
            yield "synthetic smooth 64x96x128", synthetic("smooth", (64, 96, 128), seed=2)
        else:
            yield n, load(DatasetSpec(ref=n))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sz3", required=True, help="path to the sz3 command-line tool")
    ap.add_argument("--rel", type=float, nargs="+", default=[1e-2, 1e-3, 1e-4, 1e-5])
    ap.add_argument("--method", choices=["linear", "cubic"], default="cubic")
    ap.add_argument("--direction", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=1.25)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--precision", choices=["float64", "field"], default="float64",
                    help="native prediction arithmetic; 'field' computes in float32 as SZ3 does")
    ap.add_argument("fields", nargs="+", help="'synthetic' and/or catalog refs")
    a = ap.parse_args()
    p = native(a.method, a.direction, a.alpha, a.beta, a.precision)
    print("| field | rel | SZ3 bytes | native bytes | native/SZ3 | identical | code differs | max err/eb SZ3 | native |")
    print("|---|---|---|---|---|---|---|---|---|")
    with tempfile.TemporaryDirectory() as td:
        for name, x in fields(a.fields):
            x = np.ascontiguousarray(x, dtype=np.float32)
            rng = float(x.max()) - float(x.min())
            for rel in a.rel:
                eb = rel * rng
                s_size, s_rec = run_sz3(a.sz3, x, eb, a.method, a.direction, a.alpha, a.beta, Path(td))
                enc, n_rec = p.compress_with_reconstruction(x, ErrorBound("abs", eb))
                d = np.abs(n_rec.astype(np.float64) - s_rec.astype(np.float64))
                same = float(np.mean(n_rec == s_rec))
                differs = float(np.mean(d > 0.5 * eb / a.beta))
                es = float(np.abs(s_rec.astype(np.float64) - x).max() / eb)
                en = float(np.abs(n_rec.astype(np.float64) - x).max() / eb)
                print(f"| {name} | {rel:g} | {s_size} | {len(enc.payload)} | {len(enc.payload) / s_size:.3f} "
                      f"| {same:.4%} | {differs:.4%} | {es:.3f} | {en:.3f} |", flush=True)


if __name__ == "__main__":
    main()
