# First experiments

Three small experiments that exercise the whole stack (SDRBench fields with
checksums, LibPressio compressors, the native PQE pipeline, provenance store,
reports) and each answer one question.

| | Question | Compressors | Fields |
|---|---|---|---|
| [E1](e1-rd-baseline.yaml) | Where do the LibPressio compressors sit, and where does a plain Lorenzo PQE pipeline sit among them? | SZ3, QoZ, ZFP, MGARD, SZx, `pqe/lorenzo-linear-huffman-zstd`, and the best E4 arms `zero \| fixed+bsc`, `lorenzo \| fixed+bsc` | 10 full-size fields from Hurricane, Miranda, CESM-ATM; rel 1e-1 to 1e-6 |
| [E2](e2-pqe-vs-sz3-lorenzo.yaml) | Does the native PQE pipeline reproduce SZ3 when both run the same algorithm? | SZ3 restricted to Lorenzo (no regression, no interpolation) vs. the same PQE preset | 7 fields; rel 1e-2 to 1e-5 |
| [E3](e3-fixed-psnr.yaml) | How many bits does a MaxAE quantizer waste when the real target is PSNR? | SZ3, ZFP, PQE Lorenzo | 4 fields (3 cropped); PSNR 40 to 100 dB |
| E4 ([SDRBench](e4-prediction-sdrbench.yaml), [xarray](e4-prediction-xarray.yaml)) | Is prediction useful at all under a pointwise abs bound with a linear quantizer? | Same linear quantizer; predictor zero / Lorenzo / Lorenzo-2 × backend Huffman, Huffman+zstd, fixed-width codes + gzip / zstd / bzip2 / BSC | 7 cropped SDRBench fields, or NCEP air + ERA-Interim u, z; rel 1e-1 to 1e-6 |
| E5 ([SDRBench](e5-interp-bsc.yaml), [xarray](e5-interp-bsc-xarray.yaml)) | Does SZ3's predictor (multilevel cubic interpolation, level-wise bounds) plus BSC beat SZ3 at every bound? | SZ3, QoZ, SZ3 interpolation-only; native interpolation into Huffman+zstd (reproduces SZ3) and into BSC (visiting / raster order, with / without level-wise bounds); Lorenzo into BSC | E1's 10 full-size fields (or NCEP air + ERA-Interim u, z); rel 1e-1 to 1e-6 |
| E6 ([SDRBench](e6-equivalence-sdrbench.yaml), [xarray](e6-equivalence-xarray.yaml)) | Does PQE with Lorenzo reconstruct exactly what direct quantization does, with codes = integer Lorenzo difference of the direct codes (Theorem 1)? Where not, why? | The framework's own PQ loop: zero vs. Lorenzo-1/-2, linear quantizer 2^24 bins, run by `fpcbench equivalence` | E4 fields, or xarray + synthetic float32/float64; rel 1e-1 to 1e-6 |
| E7 ([SDRBench 3D](e7-scan-order-sdrbench.yaml), [2D](e7-scan-order-sdrbench-2d.yaml), [xarray](e7-scan-order-xarray.yaml)) | How much of BSC's gain over order-0 entropy comes from the scan order of the codes? | Same codes (zero / Lorenzo-1) serialized in C order, every other axis order, Morton, Hilbert, a fixed shuffle; into BSC, bzip2, zstd (Huffman as invariance check) | E4 fields (split by dimension), or xarray + synthetic; rel 1e-1 to 1e-5 |

### All fields (E1-full, E4-full)

[e1-full.yaml](e1-full.yaml) and [e4-full.yaml](e4-full.yaml) run E1 and E4
unchanged on every field of Hurricane-ISABEL, Miranda, CESM-ATM and NYX except
the seven Hurricane `*.log10` transforms (44 fields, full size; the rule and
how constant fields are handled are in the header of `e1-full.yaml`). They take
their compressors from E1 and the SDRBench E4 (`compressors_from`), so arms
added there are run here too, and generate the field list from the catalog
(`datasets_from`); `fpcbench expand FILE` prints the expanded experiment, which
is also what the store records. Run them with `scripts/run-full-experiments.sh`
(own store, `results/full-experiments.sqlite`); it lists disk (about 7 GB of
fields), time (E1-full about 12-15 CPU hours, E4-full about 80) and memory
notes. Plots are split into pages of 12 fields (8 for the E4 grid).

## Run them

From the virtualenv that sees LibPressio (README, "Installing LibPressio with
Spack"), with `pip install -e '.[plot]'`:

```bash
scripts/run-first-experiments.sh            # e4x e4 e1 e2 e3; or name some: e4x e2
scripts/run-first-experiments.sh e1 e5      # E5 after E1: SZ3, QoZ and Lorenzo+BSC runs are reused
scripts/run-first-experiments.sh e6 e7 e7-2d  # equivalence check and scan-order ablation (SDRBench)
```

`e4x` needs no SDRBench download: it uses two small netCDF files from the
xarray tutorial data (catalog [`datasets/xarray.yaml`](../datasets/xarray.yaml),
archive and field checksums pinned), and needs scipy (`.[netcdf]`).

The script

1. downloads the SDRBench archives the experiments need (Hurricane ~1.25 GB,
   Miranda ~1.87 GB, CESM-ATM ~1.47 GB), extracts only the fields used into
   `data/sdrbench/<dataset>/`, and deletes the archives;
2. records the SHA-256 of every archive and field in
   [`datasets/sdrbench.sha256`](../datasets/sdrbench.sha256) on the first
   download, then stops so you can commit that file (runs refuse a dirty
   tree); later fetches and every run verify against it;
3. runs each experiment into `results/first-experiments.sqlite`;
4. writes `results/<experiment>/{runs.csv, summary.md, *.png}`.

Single steps:

```bash
fpcbench data list                                        # catalog, what is present, what is checksummed
fpcbench data fetch Hurricane-ISABEL Pf48 TCf48           # or: --for experiments/e1-rd-baseline.yaml
fpcbench data verify                                      # re-hash present files
fpcbench run experiments/e2-pqe-vs-sz3-lorenzo.yaml --db results/first-experiments.sqlite
fpcbench report results/first-experiments.sqlite -e e2-pqe-vs-sz3-lorenzo -o results/e2
```

Rough run times on a laptop, single-threaded: E1 and E2 are dominated by the
NumPy reference pipeline (a few seconds per 25 M-value field and bound for the
predictor and quantizer; the E1 BSC arms take about a minute each at full size,
decoding slower than encoding); E3's searches take 10 to 20 compress/decompress
probes per run. The PQE searches skip the pure-Python Huffman decoder by using
the encoder's own reconstruction, which a test checks is identical to the
decoder's output.

## What to look at

**E1** `rate_distortion.png`: PSNR against bits per value per field. PSNR
hides how much of its max-error budget a compressor uses, so for the pointwise
bound itself look at `rate_vs_bound.png` (bits per value at each requested
bound) and `size_vs_reference.png` (compressed size relative to SZ3 at the same
bound, below 1 = smaller). Lines join valid runs only; bound violations (x) and
raw copies (hollow square) are drawn as separate marks. For an E1 database from
before this hint existed: `fpcbench report DB -e e1-rd-baseline -o DIR --reference sz3`.
Runs whose reconstruction is bit-exact at CR of about 1 under a non-zero bound
(a compressor that stored the input raw, as MGARD-X does when its output would
be larger) are listed under "Suspicious runs" and left out of tables and plots;
the run log marks them `SUSPECT`.
`summary.md` opens with bits per value of every compressor side by side
(one row per field and bound, best in bold, wins counted), then the long
table, which also lists max error over bound (should be at most 1),
violations (should be 0) and throughput. Compressors that do not expose
`pressio:abs` are refused rather than run without a bound: fpzip and bit
grooming need a native-option sweep (`fpzip:prec`, `bit_grooming:n_sig_digits`),
which is not built yet.

**E2** `candidate_vs_baseline.png` and the "pqe-lorenzo vs. sz3-lorenzo" table:
size ratio and PSNR difference per field and bound. Agreement should be close
but not exact, because

- SZ3 predicts and reconstructs in the field's dtype (float32 for Hurricane
  and CESM), the reference backend in float64;
- SZ3 walks the field block by block (6³ in 3D, 16² in 2D), the reference in
  anti-diagonal hyperplanes; prediction is the same Lorenzo stencil on
  reconstructed values, but block boundaries may be handled differently;
- Huffman tree construction and container formats differ (headers, how
  outliers are stored).

Size ratios within a few percent mean the PQE abstractions reproduce SZ3. A
larger, systematic gap is a finding to chase before building new stages on
top.

**E3** `fixed_psnr.png` and the "Fixed-PSNR targets" table. For each target:
`convert` (SZ3's closed-form PSNR to abs bound, which assumes errors uniform in
[-eb, eb]) versus `search` (bisection to the loosest bound meeting the target
on that field). Columns: overshoot of each (achieved minus target PSNR), the
bound ratio, and the bit-rate saving of search over convert. Expect large
savings for ZFP (its errors are far below its tolerance) and at low PSNR for
prediction-based compressors (most codes are zero, so the error is the
prediction residual, not uniform). `convert` can also *miss* a target
(`status = target_missed`) when the errors pile up near ±eb. This is the
baseline an L2-targeted quantizer has to beat: it should reach the target in
one shot, with at most search's rate.

**E4** `prediction_grid.png` (rows: fields; columns: backends, then the
order-0 entropy of the codes; lines: predictors) and the "Bits per value by
predictor and backend" table with the best arm per row. All arms share one
linear quantizer with 2^24 bins, so direct quantization never runs out of
codes and the arms differ only in what is quantized and how codes are coded.
How to read it:

- *H0 column*: the coder-independent rate. If Lorenzo's H0 is below zero's,
  prediction concentrates the code distribution.
- *Huffman alone*: costs at least 1 bit per value, so at loose bounds it hides
  how good the predictor is (H0 can be far below 1).
- *+ zstd*: zstd models runs and repeats. Direct quantization of a smooth
  field at a loose bound produces long runs of identical codes, which zstd
  exploits as an implicit "previous value" predictor. A zero-predictor win that
  appears only with zstd at loose bounds comes from that, not from the
  quantizer.
- *fixed + gzip / zstd / bzip2 / BSC*: no entropy coder; the codes go to the
  general-purpose coder as 32-bit little-endian integers (2^24 bins), as in
  Richter & Schäfer (IEEE Access) for univariate series. The coders are in
  order of increasing context: LZ77 with a 32 KiB window (gzip), LZ77 with a
  large window and a better entropy stage (zstd), BWT + MTF + Huffman (bzip2),
  BWT + QLFC with LZP preprocessing (BSC). If the advantage of prediction
  shrinks along that order, the coder is doing the decorrelation.
- BSC needs libbsc, which is in neither Spack nor PyPI:
  `scripts/build-libbsc.sh` builds the pinned v3.4.1 into `.local/libbsc`
  (no `-march=native`, no OpenMP, so the output is identical on every
  machine). The run script builds it when an experiment needs it; its version,
  commit and library hash are recorded with every run.

The xarray fields are int16-packed in the source file (air on a 0.01 K grid,
u on a ~0.0016 m/s grid), so the tightest bounds approach lossless coding of
that grid. Results from this sandbox (no SDRBench access) are in
[`results/e4-prediction-xarray/`](results/e4-prediction-xarray/).

**E5** Same tables and plots as E1, with SZ3 as the reference
(`size_vs_reference.png`) and two checks:

- *Is the native predictor SZ3's?* `candidate_vs_baseline.png` compares
  `interp | huffman+zstd` (preset `pqe/interp-sz3-huffman-zstd`) with
  `sz3-interp` (SZ3 v3.x `ALGO_INTERP`: cubic, direction 0, anchors and
  alpha/beta at SZ3's defaults). The native pipeline predicts in float32 as
  SZ3 does, and its reconstruction is bit-identical to SZ3 v3.4.0 on synthetic
  and xarray fields (`scripts/compare-interp-sz3.py --precision field`, run
  against a CMake build of SZ3), so the size ratio (0.8 to 1.1 there) is only
  Huffman and container differences. A PSNR difference other than 0 would mean
  the LibPressio build runs a different SZ3 version; the build record of each
  run names it.
- *Does BSC help a strong predictor?* `interp | fixed+bsc` sends the very same
  codes as 32-bit words to BSC instead of Huffman + zstd. Against `sz3` (the
  full, tuned SZ3) this is the headline: below 1 in `size_vs_reference.png`
  means interpolation + BSC wins. `interp raster` (codes in raster instead of
  visiting order) and `interp uniform` (no level-wise bounds) are ablations;
  `lorenzo | fixed+bsc` is E1's best arm at tight bounds.

The predictor, its traversal and the level-wise bound policy are separate
components (`interp`, `interpolation`, `interp_levelwise` in
`fpcbench/pqe/interpolation.py`); their docstrings list every difference from
SZ3. On the xarray fields in this sandbox, `interp | fixed+bsc` was below the
SZ3 v3.4.0 command-line tool (default algorithm, with its tuning) in 19 of 24
rows, by up to 2.3x on ERA-Interim z, and above it at rel 0.1 and rel <= 1e-4
on NCEP air ([`results/e5-interp-bsc-xarray/`](results/e5-interp-bsc-xarray/)).

**E6** `summary.md` of `fpcbench equivalence` (one row per field, bound and
Lorenzo arm; CSV next to it). In exact arithmetic the Lorenzo arm reconstructs
`D·round(x/D)` (D = 2 eb) at every point and its codes are `(I - W) k`. The
columns say where the implementation departs from that and why:

- *outliers*: zero arm (how many beyond the 2^24 bin limit; the rest are
  points within an ulp of a cell edge whose dtype-rounded value exceeds eb)
  and Lorenzo arm.
- *identical / ulp-only*: bit-identical reconstructions, and those in the
  same cell with different last bits (`p + D r` and `D k` round differently).
- *drift*: largest offset of the Lorenzo arm's effective lattice from the
  direct one, in units of D. The prediction is a float sum of reconstructed
  values, and their rounding errors feed the next prediction, so the lattice
  offset is rounding noise integrated by `(I - W)^-1` (one cumulative sum per
  axis for Lorenzo-1, two for Lorenzo-2). Once it reaches D/2 the arm
  reconstructs some points in the neighbouring cell (*flips*, still within
  the bound) and the codes stop matching `(I - W) k` (*!=Dk*).
- *ties*: values exactly on a rounding tie (round-half-even is not
  shift-invariant either); *viol*: bound violations (must be 0).

The test (`tests/test_equivalence.py`) checks the exact case bit for bit
(dyadic values and bin width, where every float operation is exact) and that
the checker attributes outliers and drift.

**E7** `scan_order.png` (rows: fields; columns: predictor × backend; lines:
bits/value relative to C order, H0 dashed) and the tables "Rate relative to
the reference order" and "Share of the context gain retained" (gain = H0 -
bits/value, as a fraction of the C-order gain), then bits per value per order
for each predictor and backend. The PQ loop is the same in every arm; `coder:
{type: scan, order: ..., inner: {type: fixed}}` only permutes the code stream
(and inverts it on decode). Huffman runs in C and shuffled order must give the
same rate. `scripts/make-scan-experiments.py` writes the three YAML files.

## Provenance

Every run row links the field's content hash, its source file's hash (and the
catalog checksum it was verified against), the fully resolved compressor
config, the build (LibPressio and plugin versions, shared-library hashes),
the code version (git commit, plus the diff if dirty) and the machine
environment. Cropped fields (`subset`) are distinct fields with their own
hash and a locator naming the crop. The experiment's spec hash leaves out
machine-local paths, so the same experiment hashes the same on every machine.
