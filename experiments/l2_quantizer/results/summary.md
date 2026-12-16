# L2 quantizer results (results)

Bits per value (hyperplane + Huffman + zstd; predictor per the directory) at each PSNR target.
`saving` = rdoq-1-cap1-calibrated vs. linear-sz3conv. `maxerr x` = max abs error, rdoq-cap1 / linear-sz3conv.

| field | target dB | linear-sz3conv | linear-calibrated | rdoq-1-calibrated | rdoq-0.5-calibrated | rdoq-1-cap1-calibrated | saving | maxerr x |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| era-interim-u-6x241x480 | 30 | 0.270 (30.3 dB) | 0.260 | 0.192 | 0.157 | 0.180 | -33.5% | 1.40 |
| era-interim-u-6x241x480 | 40 | 0.603 | 0.602 | 0.441 | 0.454 | 0.440 | -27.1% | 1.54 |
| era-interim-u-6x241x480 | 50 | 1.115 | 1.111 | 0.845 | 0.930 | 0.842 | -24.5% | 1.63 |
| era-interim-u-6x241x480 | 60 | 1.611 | 1.611 | 1.279 | 1.437 | 1.280 | -20.6% | 1.77 |
| era-interim-u-6x241x480 | 70 | 2.120 | 2.119 | 1.888 | 1.995 | 1.889 | -10.9% | 1.88 |
| ncep-air-730x25x53 | 30 | 1.078 | 1.065 | 0.723 | 0.788 | 0.723 | -32.9% | 1.65 |
| ncep-air-730x25x53 | 40 | 1.640 | 1.640 | 1.316 | 1.433 | 1.316 | -19.7% | 1.77 |
| ncep-air-730x25x53 | 50 | 2.248 | 2.245 | 2.118 | 2.167 | 2.117 | -5.8% | 1.59 |
| ncep-air-730x25x53 | 60 | 3.402 | 3.394 | 3.384 | 3.380 | 3.378 | -0.7% | 1.99 |
| ncep-air-730x25x53 | 70 | 4.942 | 4.928 | 4.959 | 4.926 | 4.927 | -0.3% | 2.01 |
| synthetic-smooth+noise-96^3 | 30 | 0.819 | 0.810 | 0.583 (30.6 dB) | 0.415 | 0.467 | -43.0% | 1.54 |
| synthetic-smooth+noise-96^3 | 40 | 1.452 | 1.448 | 0.943 | 1.063 | 0.927 | -36.2% | 1.69 |
| synthetic-smooth+noise-96^3 | 50 | 1.779 | 1.774 | 1.327 | 1.548 | 1.343 | -24.5% | 1.81 |
| synthetic-smooth+noise-96^3 | 60 | 2.456 | 2.400 | 2.206 | 2.294 | 2.206 | -10.2% | 1.69 |
| synthetic-smooth+noise-96^3 | 70 | 3.786 | 3.777 | 3.738 | 3.755 | 3.738 | -1.3% | 1.93 |
| synthetic-smooth-96^3 | 30 | 0.873 | 0.860 | 0.701 (31.5 dB) | 0.453 | 0.504 | -42.3% | 1.57 |
| synthetic-smooth-96^3 | 40 | 1.464 | 1.461 | 0.969 | 1.083 | 0.953 | -34.9% | 1.68 |
| synthetic-smooth-96^3 | 50 | 1.652 | 1.652 | 1.216 | 1.405 | 1.212 | -26.6% | 1.77 |
| synthetic-smooth-96^3 | 60 | 1.708 | 1.708 | 1.335 | 1.506 | 1.334 | -21.9% | 1.84 |
| synthetic-smooth-96^3 | 70 | 1.913 | 1.910 | 1.673 | 1.772 | 1.674 | -12.5% | 1.89 |

## BD-rate vs. linear (negative = fewer bits at equal PSNR)

| field | rdoq-0.5 | rdoq-1 | rdoq-2 | rdoq-1-cap1 |
| --- | --- | --- | --- | --- |
| era-interim-u-6x241x480 | -17.8% | -17.8% | -4.7% | -17.9% |
| ncep-air-730x25x53 | -9.2% | -11.8% | +0.3% | -11.9% |
| synthetic-smooth+noise-96^3 | -20.3% | -19.4% | -9.3% | -21.2% |
| synthetic-smooth-96^3 | -21.0% | -23.0% | -17.4% | -23.8% |
