# e4-prediction-xarray

- experiment id: `eb735707-3fbf-40f2-bdac-6ce48be81c8f`
- started 2026-12-16T19:02:48.915258+00:00, finished 2026-12-16T19:05:32.431800+00:00
- code: `6e85c766b752`, environment: `3b6a03ff5e32`

Runs by status: ok 216

## Bits per value by predictor and backend

Each cell: bits per value (lower is better); the best predictor per backend is in bold. `H0` is the order-0 entropy of the quantization codes (outliers and tables excluded), the coder-independent rate of each predictor.

| field | bound | zero huffman | lorenzo huffman | lorenzo2 huffman | zero huffman+zstd | lorenzo huffman+zstd | lorenzo2 huffman+zstd | zero fixed+zstd | lorenzo fixed+zstd | lorenzo2 fixed+zstd | zero H0 | lorenzo H0 | lorenzo2 H0 | best arm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| air | rel=0.1 | 2.02 | **1.23** | 2.97 | **0.603** | 0.759 | 2.76 | **0.991** | 1.75 | 4.87 | 1.89 | 0.787 | 2.93 | zero huffman+zstd |
| air | rel=0.03 | 3.44 | **1.59** | 3.83 | 1.68 | **1.39** | 3.75 | **2.68** | 3.26 | 6.23 | 3.4 | 1.43 | 3.78 | lorenzo huffman+zstd |
| air | rel=0.01 | 4.99 | **1.97** | 4.13 | 3.55 | **1.9** | 4.13 | 4.96 | **4.27** | 6.62 | 4.96 | 1.89 | 4.09 | lorenzo huffman+zstd |
| air | rel=0.003 | 6.73 | **2.76** | 4.44 | 6.34 | **2.76** | 4.44 | 7.34 | **5.39** | 7.09 | 6.69 | 2.72 | 4.39 | lorenzo huffman |
| air | rel=0.001 | 8.3 | **4.09** | 5.27 | 8.3 | **4.09** | 5.27 | 9.34 | **6.8** | 8.08 | 8.25 | 4.05 | 5.23 | lorenzo huffman |
| air | rel=0.0003 | 9.3 | **5.82** | 6.83 | 9.25 | **5.82** | 6.83 | 10.5 | **8.57** | 9.79 | 9.19 | 5.75 | 6.75 | lorenzo huffman |
| air | rel=0.0001 | 9.25 | **6.98** | 8.4 | 9.25 | **6.98** | 8.4 | 10.6 | **9.82** | 11.8 | 9.19 | 6.91 | 8.31 | lorenzo huffman |
| air | rel=1e-05 | 9.37 | **9.23** | 12.3 | 9.26 | **9.18** | 12.2 | **11.4** | 12.9 | 16.4 | 9.18 | 8.82 | 11.6 | lorenzo huffman+zstd |
| u | rel=0.1 | 1.39 | **1.02** | 1.14 | **0.075** | 0.137 | 0.303 | **0.0972** | 0.27 | 0.583 | 1.16 | 0.111 | 0.416 | zero huffman+zstd |
| u | rel=0.03 | 2.78 | **1.09** | 1.58 | **0.318** | 0.418 | 1.03 | **0.385** | 0.941 | 1.99 | 2.75 | 0.369 | 1.28 | zero huffman+zstd |
| u | rel=0.01 | 4.33 | **1.24** | 2.55 | 0.842 | **0.827** | 2.26 | **1.06** | 1.98 | 4.07 | 4.3 | 0.805 | 2.51 | lorenzo huffman+zstd |
| u | rel=0.003 | 6.07 | **1.57** | 3.59 | 1.94 | **1.38** | 3.41 | **2.58** | 3.18 | 5.64 | 6.02 | 1.41 | 3.54 | lorenzo huffman+zstd |
| u | rel=0.001 | 7.66 | **1.93** | 4.03 | 3.73 | **1.83** | 3.95 | 4.6 | **3.98** | 6.27 | 7.6 | 1.87 | 3.98 | lorenzo huffman+zstd |
| u | rel=0.0003 | 9.4 | **2.55** | 4.42 | 7.17 | **2.48** | 4.39 | 7.09 | **4.78** | 6.82 | 9.3 | 2.47 | 4.37 | lorenzo huffman+zstd |
| u | rel=0.0001 | 10.6 | **3.7** | 5.39 | 9.77 | **3.7** | 5.39 | 8.9 | **6.09** | 7.91 | 10.4 | 3.65 | 5.34 | lorenzo huffman |
| u | rel=1e-05 | 11.3 | **6.58** | 8.58 | 10.8 | **6.54** | 8.52 | 10.3 | **8.96** | 11.5 | 11.1 | 6.45 | 8.4 | lorenzo huffman+zstd |
| z | rel=0.1 | 2.15 | **1** | 1.01 | **0.0136** | 0.0185 | 0.0342 | **0.0142** | 0.0381 | 0.059 | 2 | 0.0134 | 0.0445 | zero huffman+zstd |
| z | rel=0.03 | 2.58 | **1.01** | 1.04 | **0.029** | 0.0484 | 0.108 | **0.0305** | 0.0981 | 0.192 | 2.52 | 0.038 | 0.148 | zero huffman+zstd |
| z | rel=0.01 | 3.84 | **1.03** | 1.18 | **0.112** | 0.157 | 0.384 | **0.111** | 0.312 | 0.74 | 3.8 | 0.127 | 0.521 | zero fixed+zstd |
| z | rel=0.003 | 5.18 | **1.06** | 1.69 | **0.31** | 0.338 | 1.14 | **0.257** | 0.744 | 2.15 | 5.14 | 0.284 | 1.44 | zero fixed+zstd |
| z | rel=0.001 | 6.62 | **1.17** | 3.54 | 0.747 | **0.641** | 3.14 | **0.642** | 1.5 | 5.04 | 6.58 | 0.614 | 3.5 | lorenzo huffman+zstd |
| z | rel=0.0003 | 8.35 | **1.43** | 3.92 | 1.86 | **1.15** | 3.75 | **1.8** | 2.64 | 5.91 | 8.28 | 1.18 | 3.86 | lorenzo huffman+zstd |
| z | rel=0.0001 | 9.98 | **1.71** | 4 | 3.92 | **1.52** | 3.89 | 3.58 | **3.45** | 6.13 | 9.85 | 1.59 | 3.95 | lorenzo huffman+zstd |
| z | rel=1e-05 | 14 | **2.55** | 4.54 | 12.1 | **2.55** | 4.54 | 8.8 | **4.94** | 6.93 | 13.1 | 2.47 | 4.47 | lorenzo huffman |

Wins (rows where the predictor is best, per backend): huffman: zero 0, lorenzo 24, lorenzo2 0; huffman+zstd: zero 7, lorenzo 17, lorenzo2 0; fixed+zstd: zero 13, lorenzo 11, lorenzo2 0

Best arm overall: lorenzo huffman+zstd 11, lorenzo huffman 6, zero huffman+zstd 5, zero fixed+zstd 2
