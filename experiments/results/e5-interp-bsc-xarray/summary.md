# e5-interp-bsc-xarray

- experiment id: `1b88d283-111b-4003-bf28-f4af8895c5b1`
- started 2026-12-16T23:35:41.642059+00:00, finished 2026-12-16T23:36:02.813094+00:00
- code: `d7ace300f385`, environment: `57780e0cdef9`

Runs by status: error 72, ok 120

Execution: 120 runs with 4 concurrent workers, 1 thread(s) each. Timings of parallel runs share memory bandwidth and caches with other runs; rerun with `--jobs 1` for timing comparisons.

Largest measured run: 0.36 GiB peak memory (interp | huffman+zstd on air, rel=1e-05).

## Errors (first line of each distinct message)

- sz3: `ImportError: LibPressio Python bindings not found. They are not on PyPI; build them with Spack, e.g. `spack add libpressio@1.0.6 +python +sz3 +zfp` from robertu94/spack_packages, then `pip install -e `
- qoz: `ImportError: LibPressio Python bindings not found. They are not on PyPI; build them with Spack, e.g. `spack add libpressio@1.0.6 +python +sz3 +zfp` from robertu94/spack_packages, then `pip install -e `
- sz3-interp: `ImportError: LibPressio Python bindings not found. They are not on PyPI; build them with Spack, e.g. `spack add libpressio@1.0.6 +python +sz3 +zfp` from robertu94/spack_packages, then `pip install -e `

## Bits per value by compressor

Lowest rate per row in bold; `!` = bound violated (not eligible). Best in interp | huffman+zstd 1, interp | fixed+bsc 8, interp raster | fixed+bsc 2, interp uniform | fixed+bsc 5, lorenzo | fixed+bsc 8 of 24 rows.

| field | bound | interp \| huffman+zstd | interp \| fixed+bsc | interp raster \| fixed+bsc | interp uniform \| fixed+bsc | lorenzo \| fixed+bsc | best |
|---|---|---|---|---|---|---|---|
| air | rel=0.1 | **0.132** | 0.142 | 0.164 | 0.212 | 0.657 | interp \| huffman+zstd |
| air | rel=0.03 | 0.6 | 0.592 | **0.58** | 0.607 | 1.24 | interp raster \| fixed+bsc |
| air | rel=0.01 | 1.4 | 1.32 | 1.33 | **1.31** | 1.83 | interp uniform \| fixed+bsc |
| air | rel=0.003 | 2.84 | 2.59 | 2.67 | **2.54** | 2.66 | interp uniform \| fixed+bsc |
| air | rel=0.001 | 4.45 | 4.05 | 4.24 | 3.99 | **3.75** | lorenzo \| fixed+bsc |
| air | rel=0.0003 | 6.24 | 5.86 | 6.13 | 5.8 | **5.4** | lorenzo \| fixed+bsc |
| air | rel=0.0001 | 7.89 | 7.57 | 7.85 | 7.5 | **6.54** | lorenzo \| fixed+bsc |
| air | rel=1e-05 | 11.4 | 10.9 | 11.2 | 10.8 | **8.78** | lorenzo \| fixed+bsc |
| u | rel=0.1 | 0.136 | 0.135 | **0.13** | 0.181 | 0.141 | interp raster \| fixed+bsc |
| u | rel=0.03 | 0.265 | **0.23** | 0.237 | 0.261 | 0.411 | interp \| fixed+bsc |
| u | rel=0.01 | 0.434 | **0.306** | 0.337 | 0.337 | 0.778 | interp \| fixed+bsc |
| u | rel=0.003 | 0.84 | **0.516** | 0.564 | 0.553 | 1.28 | interp \| fixed+bsc |
| u | rel=0.001 | 1.55 | **0.967** | 1.07 | 0.989 | 1.71 | interp \| fixed+bsc |
| u | rel=0.0003 | 2.99 | 1.9 | 2.22 | **1.88** | 2.28 | interp uniform \| fixed+bsc |
| u | rel=0.0001 | 4.63 | 3.14 | 3.74 | **3.1** | 3.36 | interp uniform \| fixed+bsc |
| u | rel=1e-05 | 8.68 | 6.42 | 7.62 | 6.36 | **5.96** | lorenzo \| fixed+bsc |
| z | rel=0.1 | 0.0408 | 0.0396 | 0.036 | 0.0536 | **0.0228** | lorenzo \| fixed+bsc |
| z | rel=0.03 | 0.0993 | 0.083 | 0.0861 | 0.119 | **0.0537** | lorenzo \| fixed+bsc |
| z | rel=0.01 | 0.219 | 0.166 | 0.174 | 0.192 | **0.161** | lorenzo \| fixed+bsc |
| z | rel=0.003 | 0.292 | **0.205** | 0.225 | 0.245 | 0.338 | interp \| fixed+bsc |
| z | rel=0.001 | 0.414 | **0.26** | 0.306 | 0.287 | 0.604 | interp \| fixed+bsc |
| z | rel=0.0003 | 0.723 | **0.369** | 0.426 | 0.392 | 1.01 | interp \| fixed+bsc |
| z | rel=0.0001 | 1.33 | **0.604** | 0.67 | 0.633 | 1.36 | interp \| fixed+bsc |
| z | rel=1e-05 | 3.75 | 2.28 | 2.58 | **2.24** | 2.39 | interp uniform \| fixed+bsc |

## Rate-distortion

| field | compressor | bound | CR | bits/value | PSNR dB | max err / bound | violations | comp MiB/s | decomp MiB/s |
|---|---|---|---|---|---|---|---|---|---|
| air | lorenzo \| fixed+bsc | rel=1e-05 | 3.65 | 8.78 | 105 | 0.992 | 0 | 12 | 15.4 |
| air | lorenzo \| fixed+bsc | rel=0.0001 | 4.89 | 6.54 | 84.8 | 0.999 | 0 | 12.2 | 16.4 |
| air | lorenzo \| fixed+bsc | rel=0.0003 | 5.92 | 5.4 | 75.2 | 0.999 | 0 | 12.7 | 17.4 |
| air | lorenzo \| fixed+bsc | rel=0.001 | 8.53 | 3.75 | 64.7 | 1 | 0 | 13.3 | 18.1 |
| air | lorenzo \| fixed+bsc | rel=0.003 | 12.1 | 2.66 | 55.2 | 1 | 0 | 13.4 | 19 |
| air | lorenzo \| fixed+bsc | rel=0.01 | 17.5 | 1.83 | 44.8 | 0.997 | 0 | 14 | 19.2 |
| air | lorenzo \| fixed+bsc | rel=0.03 | 25.9 | 1.24 | 35.2 | 0.998 | 0 | 15.3 | 20.7 |
| air | lorenzo \| fixed+bsc | rel=0.1 | 48.7 | 0.657 | 24.7 | 0.999 | 0 | 17.5 | 22.2 |
| air | interp \| fixed+bsc | rel=1e-05 | 2.94 | 10.9 | 105 | 0.992 | 0 | 18.2 | 23.7 |
| air | interp \| fixed+bsc | rel=0.0001 | 4.23 | 7.57 | 85 | 0.999 | 0 | 19 | 29.1 |
| air | interp \| fixed+bsc | rel=0.0003 | 5.46 | 5.86 | 75.5 | 0.999 | 0 | 19.4 | 30.6 |
| air | interp \| fixed+bsc | rel=0.001 | 7.91 | 4.05 | 65 | 1 | 0 | 20.9 | 33.9 |
| air | interp \| fixed+bsc | rel=0.003 | 12.4 | 2.59 | 55.6 | 1 | 0 | 22.3 | 38 |
| air | interp \| fixed+bsc | rel=0.01 | 24.3 | 1.32 | 45.8 | 1 | 0 | 28.1 | 45 |
| air | interp \| fixed+bsc | rel=0.03 | 54.1 | 0.592 | 37.6 | 1 | 0 | 36.6 | 55.6 |
| air | interp \| fixed+bsc | rel=0.1 | 225 | 0.142 | 29.5 | 1 | 0 | 44.7 | 63.6 |
| air | interp \| huffman+zstd | rel=1e-05 | 2.81 | 11.4 | 105 | 0.992 | 0 | 11.7 | 11 |
| air | interp \| huffman+zstd | rel=0.0001 | 4.06 | 7.89 | 85 | 0.999 | 0 | 16.7 | 13.9 |
| air | interp \| huffman+zstd | rel=0.0003 | 5.13 | 6.24 | 75.5 | 0.999 | 0 | 18.7 | 14.1 |
| air | interp \| huffman+zstd | rel=0.001 | 7.2 | 4.45 | 65 | 1 | 0 | 21.1 | 13.8 |
| air | interp \| huffman+zstd | rel=0.003 | 11.3 | 2.84 | 55.6 | 1 | 0 | 25.4 | 14.1 |
| air | interp \| huffman+zstd | rel=0.01 | 22.9 | 1.4 | 45.8 | 1 | 0 | 29.1 | 12.8 |
| air | interp \| huffman+zstd | rel=0.03 | 53.3 | 0.6 | 37.6 | 1 | 0 | 20.3 | 14 |
| air | interp \| huffman+zstd | rel=0.1 | 242 | 0.132 | 29.5 | 1 | 0 | 30.1 | 15.4 |
| air | interp uniform \| fixed+bsc | rel=1e-05 | 2.97 | 10.8 | 105 | 0.992 | 0 | 18 | 24 |
| air | interp uniform \| fixed+bsc | rel=0.0001 | 4.27 | 7.5 | 84.8 | 0.999 | 0 | 18.9 | 28.8 |
| air | interp uniform \| fixed+bsc | rel=0.0003 | 5.52 | 5.8 | 75.2 | 0.999 | 0 | 19 | 30.3 |
| air | interp uniform \| fixed+bsc | rel=0.001 | 8.03 | 3.99 | 64.8 | 1 | 0 | 19.8 | 32.5 |
| air | interp uniform \| fixed+bsc | rel=0.003 | 12.6 | 2.54 | 55.3 | 1 | 0 | 23 | 37 |
| air | interp uniform \| fixed+bsc | rel=0.01 | 24.5 | 1.31 | 45.3 | 1 | 0 | 26.9 | 43.3 |
| air | interp uniform \| fixed+bsc | rel=0.03 | 52.7 | 0.607 | 36.7 | 1 | 0 | 34 | 52.6 |
| air | interp uniform \| fixed+bsc | rel=0.1 | 151 | 0.212 | 27.2 | 1 | 0 | 50.8 | 66.2 |
| air | interp raster \| fixed+bsc | rel=1e-05 | 2.85 | 11.2 | 105 | 0.992 | 0 | 18.6 | 24.1 |
| air | interp raster \| fixed+bsc | rel=0.0001 | 4.07 | 7.85 | 85 | 0.999 | 0 | 20.3 | 30.4 |
| air | interp raster \| fixed+bsc | rel=0.0003 | 5.22 | 6.13 | 75.5 | 0.999 | 0 | 20 | 32.6 |
| air | interp raster \| fixed+bsc | rel=0.001 | 7.54 | 4.24 | 65 | 1 | 0 | 22.2 | 39.7 |
| air | interp raster \| fixed+bsc | rel=0.003 | 12 | 2.67 | 55.6 | 1 | 0 | 23.2 | 44.2 |
| air | interp raster \| fixed+bsc | rel=0.01 | 24 | 1.33 | 45.8 | 1 | 0 | 26.9 | 51.5 |
| air | interp raster \| fixed+bsc | rel=0.03 | 55.2 | 0.58 | 37.6 | 1 | 0 | 41 | 65.9 |
| air | interp raster \| fixed+bsc | rel=0.1 | 195 | 0.164 | 29.5 | 1 | 0 | 56.5 | 85.4 |
| u | lorenzo \| fixed+bsc | rel=1e-05 | 5.37 | 5.96 | 105 | 1 | 0 | 11.9 | 15.3 |
| u | lorenzo \| fixed+bsc | rel=0.0001 | 9.51 | 3.36 | 84.8 | 1 | 0 | 12.5 | 17 |
| u | lorenzo \| fixed+bsc | rel=0.0003 | 14 | 2.28 | 75.2 | 1 | 0 | 13.4 | 17.8 |
| u | lorenzo \| fixed+bsc | rel=0.001 | 18.7 | 1.71 | 64.8 | 1 | 0 | 13.6 | 18.2 |
| u | lorenzo \| fixed+bsc | rel=0.003 | 25 | 1.28 | 55.2 | 1 | 0 | 13.8 | 18.6 |
| u | lorenzo \| fixed+bsc | rel=0.01 | 41.1 | 0.778 | 44.8 | 0.999 | 0 | 15.4 | 20.2 |
| u | lorenzo \| fixed+bsc | rel=0.03 | 77.9 | 0.411 | 35.3 | 0.999 | 0 | 17.9 | 21.1 |
| u | lorenzo \| fixed+bsc | rel=0.1 | 226 | 0.141 | 25.8 | 0.999 | 0 | 19.2 | 22.7 |
| u | interp \| fixed+bsc | rel=1e-05 | 4.98 | 6.42 | 105 | 1 | 0 | 19.5 | 31 |
| u | interp \| fixed+bsc | rel=0.0001 | 10.2 | 3.14 | 85 | 1 | 0 | 22.7 | 37.2 |
| u | interp \| fixed+bsc | rel=0.0003 | 16.9 | 1.9 | 75.8 | 1 | 0 | 27.5 | 47 |
| u | interp \| fixed+bsc | rel=0.001 | 33.1 | 0.967 | 66.3 | 1 | 0 | 35.9 | 56.1 |
| u | interp \| fixed+bsc | rel=0.003 | 62 | 0.516 | 57.8 | 1 | 0 | 42.6 | 60.9 |
| u | interp \| fixed+bsc | rel=0.01 | 104 | 0.306 | 47.5 | 1 | 0 | 46.5 | 70.2 |
| u | interp \| fixed+bsc | rel=0.03 | 139 | 0.23 | 37.8 | 1 | 0 | 48.9 | 69.5 |
| u | interp \| fixed+bsc | rel=0.1 | 237 | 0.135 | 28 | 1 | 0 | 54.8 | 81.9 |
| u | interp \| huffman+zstd | rel=1e-05 | 3.69 | 8.68 | 105 | 1 | 0 | 11.1 | 11.1 |
| u | interp \| huffman+zstd | rel=0.0001 | 6.91 | 4.63 | 85 | 1 | 0 | 20.2 | 12.6 |
| u | interp \| huffman+zstd | rel=0.0003 | 10.7 | 2.99 | 75.8 | 1 | 0 | 24.7 | 13.4 |
| u | interp \| huffman+zstd | rel=0.001 | 20.6 | 1.55 | 66.3 | 1 | 0 | 30 | 14.3 |
| u | interp \| huffman+zstd | rel=0.003 | 38.1 | 0.84 | 57.8 | 1 | 0 | 33 | 15.1 |
| u | interp \| huffman+zstd | rel=0.01 | 73.8 | 0.434 | 47.5 | 1 | 0 | 34.1 | 15 |
| u | interp \| huffman+zstd | rel=0.03 | 121 | 0.265 | 37.8 | 1 | 0 | 36.5 | 15.2 |
| u | interp \| huffman+zstd | rel=0.1 | 236 | 0.136 | 28 | 1 | 0 | 36.6 | 15.8 |
| u | interp uniform \| fixed+bsc | rel=1e-05 | 5.03 | 6.36 | 105 | 1 | 0 | 19.7 | 29.8 |
| u | interp uniform \| fixed+bsc | rel=0.0001 | 10.3 | 3.1 | 84.8 | 1 | 0 | 22.8 | 36.9 |
| u | interp uniform \| fixed+bsc | rel=0.0003 | 17 | 1.88 | 75.5 | 1 | 0 | 26.6 | 44.3 |
| u | interp uniform \| fixed+bsc | rel=0.001 | 32.4 | 0.989 | 65.8 | 1 | 0 | 34.5 | 56.1 |
| u | interp uniform \| fixed+bsc | rel=0.003 | 57.8 | 0.553 | 56.8 | 1 | 0 | 39.2 | 55.4 |
| u | interp uniform \| fixed+bsc | rel=0.01 | 95 | 0.337 | 46.5 | 1 | 0 | 44.2 | 55.9 |
| u | interp uniform \| fixed+bsc | rel=0.03 | 122 | 0.261 | 36.8 | 1 | 0 | 45.9 | 65.3 |
| u | interp uniform \| fixed+bsc | rel=0.1 | 177 | 0.181 | 26.7 | 1 | 0 | 51.3 | 71.8 |
| u | interp raster \| fixed+bsc | rel=1e-05 | 4.2 | 7.62 | 105 | 1 | 0 | 20.2 | 32.1 |
| u | interp raster \| fixed+bsc | rel=0.0001 | 8.56 | 3.74 | 85 | 1 | 0 | 23.1 | 39.8 |
| u | interp raster \| fixed+bsc | rel=0.0003 | 14.4 | 2.22 | 75.8 | 1 | 0 | 26.4 | 44.1 |
| u | interp raster \| fixed+bsc | rel=0.001 | 29.8 | 1.07 | 66.3 | 1 | 0 | 35.1 | 60.4 |
| u | interp raster \| fixed+bsc | rel=0.003 | 56.7 | 0.564 | 57.8 | 1 | 0 | 42.8 | 68.3 |
| u | interp raster \| fixed+bsc | rel=0.01 | 95.1 | 0.337 | 47.5 | 1 | 0 | 48.2 | 71.9 |
| u | interp raster \| fixed+bsc | rel=0.03 | 135 | 0.237 | 37.8 | 1 | 0 | 57.3 | 90.7 |
| u | interp raster \| fixed+bsc | rel=0.1 | 246 | 0.13 | 28 | 1 | 0 | 56.6 | 82 |
| z | lorenzo \| fixed+bsc | rel=1e-05 | 13.4 | 2.39 | 105 | 1 | 0 | 13.3 | 18 |
| z | lorenzo \| fixed+bsc | rel=0.0001 | 23.5 | 1.36 | 84.8 | 1 | 0 | 14 | 18.5 |
| z | lorenzo \| fixed+bsc | rel=0.0003 | 31.6 | 1.01 | 75.2 | 1 | 0 | 15.2 | 19.7 |
| z | lorenzo \| fixed+bsc | rel=0.001 | 53 | 0.604 | 64.8 | 1 | 0 | 15.6 | 20.2 |
| z | lorenzo \| fixed+bsc | rel=0.003 | 94.6 | 0.338 | 55.2 | 1 | 0 | 18.1 | 21.4 |
| z | lorenzo \| fixed+bsc | rel=0.01 | 199 | 0.161 | 44 | 1 | 0 | 18.4 | 21.2 |
| z | lorenzo \| fixed+bsc | rel=0.03 | 596 | 0.0537 | 35.7 | 1 | 0 | 19.6 | 22.7 |
| z | lorenzo \| fixed+bsc | rel=0.1 | 1.4e+03 | 0.0228 | 22.9 | 1 | 0 | 18.4 | 21.8 |
| z | interp \| fixed+bsc | rel=1e-05 | 14.1 | 2.28 | 105 | 1 | 0 | 24 | 38.4 |
| z | interp \| fixed+bsc | rel=0.0001 | 52.9 | 0.604 | 87.5 | 1 | 0 | 40.2 | 59.9 |
| z | interp \| fixed+bsc | rel=0.0003 | 86.7 | 0.369 | 78.2 | 1 | 0 | 40.2 | 60.2 |
| z | interp \| fixed+bsc | rel=0.001 | 123 | 0.26 | 67.6 | 1 | 0 | 43.6 | 61.3 |
| z | interp \| fixed+bsc | rel=0.003 | 156 | 0.205 | 57.8 | 1 | 0 | 45.6 | 64.1 |
| z | interp \| fixed+bsc | rel=0.01 | 193 | 0.166 | 47 | 1 | 0 | 45.5 | 62.8 |
| z | interp \| fixed+bsc | rel=0.03 | 386 | 0.083 | 37.4 | 1 | 0 | 47.9 | 65.2 |
| z | interp \| fixed+bsc | rel=0.1 | 808 | 0.0396 | 26.3 | 1 | 0 | 51.4 | 70.3 |
| z | interp \| huffman+zstd | rel=1e-05 | 8.53 | 3.75 | 105 | 1 | 0 | 20.4 | 12.3 |
| z | interp \| huffman+zstd | rel=0.0001 | 24 | 1.33 | 87.5 | 1 | 0 | 26.6 | 14.6 |
| z | interp \| huffman+zstd | rel=0.0003 | 44.2 | 0.723 | 78.2 | 1 | 0 | 28.8 | 15.1 |
| z | interp \| huffman+zstd | rel=0.001 | 77.3 | 0.414 | 67.6 | 1 | 0 | 30.3 | 14.7 |
| z | interp \| huffman+zstd | rel=0.003 | 110 | 0.292 | 57.8 | 1 | 0 | 31.4 | 15.1 |
| z | interp \| huffman+zstd | rel=0.01 | 146 | 0.219 | 47 | 1 | 0 | 32.8 | 15.4 |
| z | interp \| huffman+zstd | rel=0.03 | 322 | 0.0993 | 37.4 | 1 | 0 | 34.1 | 15.8 |
| z | interp \| huffman+zstd | rel=0.1 | 783 | 0.0408 | 26.3 | 1 | 0 | 34 | 16.2 |
| z | interp uniform \| fixed+bsc | rel=1e-05 | 14.3 | 2.24 | 105 | 1 | 0 | 24.5 | 42.6 |
| z | interp uniform \| fixed+bsc | rel=0.0001 | 50.5 | 0.633 | 86.5 | 1 | 0 | 37.6 | 58.4 |
| z | interp uniform \| fixed+bsc | rel=0.0003 | 81.6 | 0.392 | 77.1 | 1 | 0 | 42.7 | 60.7 |
| z | interp uniform \| fixed+bsc | rel=0.001 | 112 | 0.287 | 66.5 | 1 | 0 | 48.4 | 68.7 |
| z | interp uniform \| fixed+bsc | rel=0.003 | 131 | 0.245 | 56.8 | 1 | 0 | 49.1 | 73.1 |
| z | interp uniform \| fixed+bsc | rel=0.01 | 166 | 0.192 | 46 | 1 | 0 | 47 | 65.2 |
| z | interp uniform \| fixed+bsc | rel=0.03 | 269 | 0.119 | 37 | 1 | 0 | 49.2 | 66.9 |
| z | interp uniform \| fixed+bsc | rel=0.1 | 597 | 0.0536 | 25.9 | 1 | 0 | 55.7 | 77 |
| z | interp raster \| fixed+bsc | rel=1e-05 | 12.4 | 2.58 | 105 | 1 | 0 | 25.5 | 43.9 |
| z | interp raster \| fixed+bsc | rel=0.0001 | 47.7 | 0.67 | 87.5 | 1 | 0 | 41.3 | 66.3 |
| z | interp raster \| fixed+bsc | rel=0.0003 | 75.1 | 0.426 | 78.2 | 1 | 0 | 46.7 | 75.4 |
| z | interp raster \| fixed+bsc | rel=0.001 | 104 | 0.306 | 67.6 | 1 | 0 | 54.6 | 90.4 |
| z | interp raster \| fixed+bsc | rel=0.003 | 142 | 0.225 | 57.8 | 1 | 0 | 53.3 | 78.9 |
| z | interp raster \| fixed+bsc | rel=0.01 | 184 | 0.174 | 47 | 1 | 0 | 50.9 | 66.6 |
| z | interp raster \| fixed+bsc | rel=0.03 | 372 | 0.0861 | 37.4 | 1 | 0 | 54.3 | 82.2 |
| z | interp raster \| fixed+bsc | rel=0.1 | 888 | 0.036 | 26.3 | 1 | 0 | 58 | 81.6 |

## interp | huffman+zstd vs. sz3-interp

Size ratio > 1 means the candidate is larger. Same field, same requested bound.

| field | bound | size ratio | PSNR diff dB | cand. max err / bound | base max err / bound |
|---|---|---|---|---|---|
