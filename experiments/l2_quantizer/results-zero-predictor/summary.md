# L2 quantizer results (results-zero-predictor)

Bits per value (hyperplane + Huffman + zstd; predictor per the directory) at each PSNR target.
`saving` = rdoq-1-cap1-calibrated vs. linear-sz3conv. `maxerr x` = max abs error, rdoq-cap1 / linear-sz3conv.

| field | target dB | linear-sz3conv | linear-calibrated | rdoq-1-calibrated | rdoq-0.5-calibrated | rdoq-1-cap1-calibrated | saving | maxerr x |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| era-interim-u-6x241x480 | 30 | 0.178 (30.3 dB) | 0.171 | 0.181 | 0.166 | 0.167 | -6.1% | 1.76 |
| era-interim-u-6x241x480 | 40 | 0.547 | 0.543 | 0.557 | 0.541 | 0.542 | -0.9% | 1.97 |
| era-interim-u-6x241x480 | 50 | 1.321 | 1.314 | 1.332 | 1.310 | 1.312 | -0.7% | 1.99 |
| era-interim-u-6x241x480 | 60 | 2.699 | 2.690 | 2.788 | 2.692 | 2.687 | -0.4% | 2.01 |
| era-interim-u-6x241x480 | 70 | 5.316 | 5.316 | 5.941 | 5.371 | 5.433 | +2.2% | 1.89 |
| ncep-air-730x25x53 | 30 | 1.005 | 0.982 | 1.395 (31.6 dB) | 0.943 | 0.983 (30.5 dB) | -2.2% | 1.86 |
| ncep-air-730x25x53 | 40 | 2.512 | 2.498 | 2.838 (41.8 dB) | 2.494 | 2.488 | -0.9% | 1.95 |
| ncep-air-730x25x53 | 50 | 4.990 | 4.990 | 5.342 | 4.977 | 4.979 | -0.2% | 1.97 |
| ncep-air-730x25x53 | 60 | 7.513 | 7.505 | 7.919 | 7.504 | 7.487 | -0.3% | 2.01 |
| ncep-air-730x25x53 | 70 | 9.186 | 9.156 | 9.034 | 9.086 | 9.076 | -1.2% | 1.49 |
| synthetic-smooth+noise-96^3 | 30 | 0.754 | 0.745 | 0.925 (30.6 dB) | 0.728 | 0.728 | -3.5% | 1.72 |
| synthetic-smooth+noise-96^3 | 40 | 2.082 | 2.067 | 2.233 (40.6 dB) | 2.049 | 2.089 | +0.4% | 1.92 |
| synthetic-smooth+noise-96^3 | 50 | 4.501 | 4.488 | 4.494 | 4.471 | 4.494 | -0.2% | 1.99 |
| synthetic-smooth+noise-96^3 | 60 | 6.577 | 6.565 | 6.588 | 6.564 | 6.559 | -0.3% | 2.00 |
| synthetic-smooth+noise-96^3 | 70 | 8.365 | 8.358 | 8.716 | 8.357 | 8.356 | -0.1% | 2.01 |
| synthetic-smooth-96^3 | 30 | 0.803 | 0.784 | 0.966 | 0.764 | 0.754 | -6.1% | 1.68 |
| synthetic-smooth-96^3 | 40 | 2.189 | 2.173 | 2.459 | 2.166 | 2.205 | +0.7% | 1.91 |
| synthetic-smooth-96^3 | 50 | 4.665 | 4.665 | 4.728 | 4.649 | 4.650 | -0.3% | 1.99 |
| synthetic-smooth-96^3 | 60 | 6.746 | 6.737 | 6.838 | 6.735 | 6.737 | -0.1% | 2.01 |
| synthetic-smooth-96^3 | 70 | 8.537 | 8.529 | 8.706 | 8.528 | 8.528 | -0.1% | 2.01 |

## BD-rate vs. linear (negative = fewer bits at equal PSNR)

| field | rdoq-0.5 | rdoq-1 | rdoq-2 | rdoq-1-cap1 |
| --- | --- | --- | --- | --- |
| era-interim-u-6x241x480 | -1.0% | +4.4% | +23.4% | -0.8% |
| ncep-air-730x25x53 | -0.3% | +7.8% | +13.7% | +0.1% |
| synthetic-smooth+noise-96^3 | -1.6% | +5.2% | +15.8% | -1.6% |
| synthetic-smooth-96^3 | -3.3% | +2.0% | +13.1% | -2.3% |
