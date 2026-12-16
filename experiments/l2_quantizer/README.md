# L2/PSNR-targeted quantization (RDOQ prototype)

Question: can a PQE compressor do better on an L2 / MSE / PSNR target than
converting the target into a point-wise bound for the uniform quantizer
(what SZ3's `PSNR` and `NORM` modes do)?

Prototype: `quantizer/rdoq` in `src/fpcbench/pqe/l2.py`, an encoder-only
rate-distortion optimized quantizer inside the closed prediction loop. The
decoder is the unchanged linear dequantizer.

```
pip install -e '.[dev]' scipy
python experiments/l2_quantizer/run.py                 # all fields, ~45 min on 1 core
python experiments/l2_quantizer/run.py --only ncep-air-730x25x53 --out experiments/l2_quantizer/results
python experiments/l2_quantizer/run.py --quick         # 48^3 crops, ~1 min
python experiments/l2_quantizer/summarize.py           # -> results/summary.md
```

Fields: two synthetic 96^3 fields, NCEP air temperature (first 730 steps,
730x25x53) and ERA-Interim u wind (6x241x480) from the xarray tutorial data,
fetched from raw.githubusercontent.com and checked by SHA-256. Both real
fields are stored packed as int16 (0.01 K resolution for air), so PSNR
targets above ~80 dB would be meaningless. SDRBench was not reachable from
the sandbox; add raw fields with `--sdrbench FILE:NXxNYxNZ`.

Results (2026-12-16) are in `results/summary.md`: at 30-50 dB, 6-43 % fewer
bits than the SZ3-converted baseline at the same PSNR; BD-rate -12 % to -24 %.
Gains vanish above ~3 bits/value. Bisection calibration of the plain
uniform quantizer buys only 0-2 %, so the gain is the quantizer's, not the
target conversion's.

## Ablation: no prediction (`--predictor zero`)

`results-zero-predictor/summary.md` repeats the run with the zero predictor
(direct quantization of the values). RDOQ then gains almost nothing: BD-rate
+0.1 % to -2.3 % with the cap, and +2 % to +8 % without it. Its gain in the
Lorenzo run therefore comes from peaked prediction residuals, where
"toward zero" means "toward the prediction" and costs few bits.

```
python experiments/l2_quantizer/run.py --predictor zero --out experiments/l2_quantizer/results-zero-predictor
python experiments/l2_quantizer/summarize.py experiments/l2_quantizer/results-zero-predictor
```
