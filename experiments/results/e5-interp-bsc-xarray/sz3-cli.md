# E5 xarray: checks against the SZ3 command-line tool (sandbox, no LibPressio)

SZ3 v3.4.0 (commit 592df79), built with CMake (`-DCMAKE_BUILD_TYPE=Release
-DSZ3_USE_BUNDLED_ZSTD=ON`, target `sz3`), float32, ABS bound = rel x value
range. The LibPressio arms of E5 could not run here; these tables stand in
for them until the full run.

## 1. Native interpolation vs. SZ3 `ALGO_INTERP` (same algorithm)

`scripts/compare-interp-sz3.py --precision field --sz3 build/tools/sz3/sz3 synthetic xarray:ncep-air/air xarray:era-interim/u xarray:era-interim/z`
(cubic, direction 0, alpha 1.25, beta 2, SZ3 default anchors; native codes in
visiting order, Huffman + zstd). "identical" = share of bit-identical
reconstructed values; "code differs" = share differing by more than half the
finest bin.

| field | rel | SZ3 bytes | native bytes | native/SZ3 | identical | code differs | max err/eb SZ3 | native |
|---|---|---|---|---|---|---|---|---|
| synthetic smooth 300x400 | 0.01 | 29877 | 27101 | 0.907 | 100.0000% | 0.0000% | 1.000 | 1.000 |
| synthetic smooth 300x400 | 0.001 | 78442 | 79613 | 1.015 | 100.0000% | 0.0000% | 1.000 | 1.000 |
| synthetic smooth 300x400 | 0.0001 | 128731 | 135281 | 1.051 | 100.0000% | 0.0000% | 1.000 | 1.000 |
| synthetic smooth 300x400 | 1e-05 | 180599 | 201968 | 1.118 | 100.0000% | 0.0000% | 1.000 | 1.000 |
| synthetic smooth 64x96x128 | 0.01 | 125056 | 125277 | 1.002 | 100.0000% | 0.0000% | 1.000 | 1.000 |
| synthetic smooth 64x96x128 | 0.001 | 449871 | 439710 | 0.977 | 100.0000% | 0.0000% | 1.000 | 1.000 |
| synthetic smooth 64x96x128 | 0.0001 | 780293 | 786876 | 1.008 | 100.0000% | 0.0000% | 1.000 | 1.000 |
| synthetic smooth 64x96x128 | 1e-05 | 1108595 | 1132530 | 1.022 | 100.0000% | 0.0000% | 1.000 | 1.000 |
| xarray:ncep-air/air | 0.01 | 172654 | 169134 | 0.980 | 100.0000% | 0.0000% | 1.000 | 1.000 |
| xarray:ncep-air/air | 0.001 | 542013 | 537618 | 0.992 | 100.0000% | 0.0000% | 1.000 | 1.000 |
| xarray:ncep-air/air | 0.0001 | 944383 | 953739 | 1.010 | 100.0000% | 0.0000% | 0.999 | 0.999 |
| xarray:ncep-air/air | 1e-05 | 1334941 | 1378761 | 1.033 | 100.0000% | 0.0000% | 0.992 | 0.992 |
| xarray:era-interim/u | 0.01 | 43392 | 37618 | 0.867 | 100.0000% | 0.0000% | 1.000 | 1.000 |
| xarray:era-interim/u | 0.001 | 144532 | 134637 | 0.932 | 100.0000% | 0.0000% | 1.000 | 1.000 |
| xarray:era-interim/u | 0.0001 | 408073 | 401770 | 0.985 | 100.0000% | 0.0000% | 1.000 | 1.000 |
| xarray:era-interim/u | 1e-05 | 706142 | 753003 | 1.066 | 99.9784% | 0.0084% | 1.000 | 1.000 |
| xarray:era-interim/z | 0.01 | 23283 | 18990 | 0.816 | 100.0000% | 0.0000% | 1.000 | 1.000 |
| xarray:era-interim/z | 0.001 | 43899 | 35925 | 0.818 | 100.0000% | 0.0000% | 1.000 | 1.000 |
| xarray:era-interim/z | 0.0001 | 120292 | 115679 | 0.962 | 99.8806% | 0.0161% | 1.000 | 1.000 |
| xarray:era-interim/z | 1e-05 | 326350 | 325451 | 0.997 | 99.9834% | 0.0059% | 1.000 | 1.000 |

The reconstruction is SZ3's, so the size differences are only Huffman tree
and container format (native smaller at loose bounds, up to 12% larger at
1e-5).

## 2. `interp | fixed+bsc` vs. SZ3 default (`ALGO_INTERP_LORENZO`, with tuning)

Bits per value; ratio below 1 = interpolation + BSC smaller.

| field | rel | SZ3 default (CLI) | interp \| fixed+bsc | ratio |
|---|---|---|---|---|
| air | 0.1 | 0.107 | 0.142 | 1.33 |
| air | 0.03 | 0.604 | 0.592 | 0.98 |
| air | 0.01 | 1.404 | 1.319 | 0.94 |
| air | 0.003 | 2.840 | 2.588 | 0.91 |
| air | 0.001 | 4.413 | 4.047 | 0.92 |
| air | 0.0003 | 6.147 | 5.863 | 0.95 |
| air | 0.0001 | 7.362 | 7.569 | 1.03 |
| air | 1e-05 | 8.907 | 10.878 | 1.22 |
| u | 0.1 | 0.149 | 0.135 | 0.91 |
| u | 0.03 | 0.302 | 0.230 | 0.76 |
| u | 0.01 | 0.500 | 0.306 | 0.61 |
| u | 0.003 | 0.931 | 0.516 | 0.55 |
| u | 0.001 | 1.666 | 0.967 | 0.58 |
| u | 0.0003 | 3.117 | 1.896 | 0.61 |
| u | 0.0001 | 4.703 | 3.141 | 0.67 |
| u | 1e-05 | 8.139 | 6.420 | 0.79 |
| z | 0.1 | 0.048 | 0.040 | 0.82 |
| z | 0.03 | 0.128 | 0.083 | 0.65 |
| z | 0.01 | 0.268 | 0.166 | 0.62 |
| z | 0.003 | 0.357 | 0.205 | 0.57 |
| z | 0.001 | 0.506 | 0.260 | 0.51 |
| z | 0.0003 | 0.840 | 0.369 | 0.44 |
| z | 0.0001 | 1.386 | 0.604 | 0.44 |
| z | 1e-05 | 3.762 | 2.275 | 0.60 |
