# Dataset catalogs

Each catalog is a manifest `<name>.yaml` plus a checksum file `<name>.sha256`
(sha256sum format, paths relative to `<data root>/<name>`). `fpcbench data fetch`
downloads, extracts or converts fields to `<data root>/<catalog>/<dataset>/<file>`
(raw little-endian, C order) and verifies every file against the checksum file. A
checksum the provider publishes is pinned up front. Where nothing is published, the
first fetch records it (trust on first use), and you commit the file so other
machines verify against yours. The manifest format is documented at the top of
`src/fpcbench/catalog.py`.

| Catalog | Datasets | Fields | Size (raw) | Checksums | Source |
|---|---:|---:|---:|---|---|
| `sdrbench` | 54 | 2,936 | 0.55 TB | pinned (all but 4 fields) | SDRBench (Globus archives, Hugging Face mirror) |
| `xarray` | 2 | 4 | 12 MB | pinned | xarray tutorial data |
| `lfzip` | 1 | 6 | 46 MB | pinned (sources and fields) | LFZip evaluation series (GitHub) |
| `fcbench` | 33 | 33 | 18 GB | first fetch | FCBench (Google Drive) |
| `openscivis` | 10 | 10 | 1.5 TB | provider sha512 + first fetch | Open SciVis Datasets (float volumes only) |

```bash
fpcbench data list --summary                       # one line per dataset
fpcbench data list --catalog sdrbench --kind grid S3D
fpcbench data fetch SCALE-LETKF T                  # one field
fpcbench data fetch --source archive NYX-log       # whole Globus archive instead of the mirror
fpcbench data fetch --catalog lfzip LFZip
```

## Field kinds

Every field has a `kind`, so experiments can keep to the data a method is meant for
(`Catalog.fields_of_kind("grid")`; `data list --kind grid`). The dtype filter is
separate: only float32/float64 fields can be experiment inputs, and a `ref` to an
integer field is refused.

| kind | meaning | examples |
|---|---|---|
| `grid` | values on a regular grid (space and/or time); neighbours mean something | Hurricane, NYX, S3D, CESM, EXAFEL frames, images |
| `series` | 1D signal ordered in time (or (time, channel)) | LFZip, Brown, FCBench sensor series |
| `particle` | per-particle attribute in storage order; index order is not spatial | HACC, EXAALT (one snapshot) |
| `trajectory` | time x particle; only the time axis is ordered | EXAALT copper/helium |
| `mesh` | values on an unstructured mesh (node order from the mesh) | XGC dpot/iden/pot0 |
| `list` | 1D values without a neighbour structure | NWChem integrals, Burtscher msg/num traces |
| `table` | rows x columns of different quantities | FCBench database sets, jane-street |
| `aux` | ids, coordinates, connectivity, peak lists: not test inputs | HACC `ID`, XGC `mesh_*`, EXAFEL peaks |

Tags add detail: `log10` (log-transformed copy of another field), `cleared` (fill
values set to 0), `time-series` (one dataset = one variable over steps), `slab`,
`detector`, `integer`.

## SDRBench (`sdrbench`)

Every SDRBench archive listed on <https://sdrbench.github.io/datasets.html> is
catalogued, except NSTX GPI (see the table). The four hand-written datasets at the top (Hurricane-ISABEL
snapshot 48, Miranda small, CESM-ATM with 18 of its 79 2D fields, NYX) are unchanged,
so E1-full/E4-full (PR 14) keep selecting the same 44 fields. Everything after the
`GENERATED` marker comes from `scripts/gen-sdrbench-catalog.py`, which reads the
catalog of the official `sdrbench` Python package (PyPI 0.1.1, BSD-3,
<https://github.com/szcompressor/sdrbench>): every archive member with dtype, C-order
shape and SHA-256, plus the Globus URL, size and MD5. Re-run it after a new
`sdrbench` release. The ten checksums previously recorded on Fabian's machine from the
Globus archives all match that catalog.

Downloads: by default `fetch` takes only the needed files from the Hugging Face
mirror (`sdrbench/<name>`, pinned to a commit; byte-identical to the archive
members), so one Hurricane time step is 100 MB instead of a 4 GB archive.
`--source archive` uses the Globus archive (MD5 checked, then sha256 recorded). The
four hand-written datasets have no `hf:` entry and still use the archive.

| Dataset(s) | Kind | dtype, shape (C order) | Notes |
|---|---|---|---|
| CESM-ATM-extra / -cleared / -3D | grid | f32 1800x3600; 3D: 26x1800x3600 | extra = the 61 2D fields not in CESM-ATM; cleared = fill set to 0 |
| Hurricane-ISABEL-{CLOUD,...,W}, -{...}-log10 | grid | f32 100x500x500, 48 steps each | 19 datasets, fields `P_01` ... `P_48`; QGRAUP comes from the QCLOUDf archive |
| NYX-log | grid | f32 512^3 | densities log10 |
| SCALE-LETKF, -log | grid | f32 98x1200x1200, 12 fields | SDRBench says 13 fields; the archive has 12 |
| QMCPACK | grid | f32 115x69x69x288 (stored); `einspline_pre` 288x115x69x69 | `einspline_pre` is the transpose the SDRBench examples use, written at fetch (checksum recorded then) |
| Miranda-big | grid | f32 96 slabs of 32x3072x3072 | concatenate on axis 0 for the 3072^3 field (116 GB) |
| S3D | grid | f64 500^3, 11 variables x 5 steps | stored as one 11 GB file per step; fetch writes each variable (`T_1.1000E-03`) |
| Basilisk-1024 / -2048 | grid | f32 1501x1024x1024 / 1001x2048x2048 | first time step is all zeros |
| EXAFEL | grid | f32 986x32x185x388 | detector panels |
| EXAFEL-raw | grid, integer | u16 10x32x185x388 | not floating point (refused as input) |
| EXAFEL-assembled | grid + aux | f32 130x1480x1552; peaks f64/i64 | |
| EXAALT | particle | f32 2,869,440 per coordinate | x, y, z, vx, vy, vz |
| EXAALT-copper-1/2, -helium-1/2 | trajectory | f32 (time, atom) | e.g. 5423x3137 |
| HACC-medium / -big / -sbig | particle | f32 1D, 281M / 1.07G / 1.62G | 1.07G x 6 fields = 26 GB |
| HACC-region-{1840,20000,24120,30210,4529} | particle (+ aux ID) | f32 1D per step, ~16M | ~100 steps, particle count varies per step; region 4507 is HTTP 404 upstream |
| NWChem, NWChem-f32 | list | f64/f32 1D, 103M-801M | two-electron integrals |
| XGC | mesh (+ aux) | f64 20694x512 per step | from `xgc.zip`; the ADIOS `.bp` variant is not catalogued |
| Brown | series | f64 33,554,433 | 3 synthetic signals; not on the mirror, checksums on first fetch |
| NSTX GPI | | | **not catalogued**: one ADIOS1 `.bp` file, and the owner asks to be contacted before results are published |

Total raw size: 0.55 TB (0.37 TB of it float grid fields), so fetch per dataset or field.

## Survey of other floating-point benchmark data

| Collection | Contents | Type | License / terms | Download | Programmatic? | Status |
|---|---|---|---|---|---|---|
| **FCBench** (Chen et al., PVLDB 17(6) 2024; github.com/hipdac-lab/FCBench) | 33 sets: 10 HPC (3 Burtscher traces, rsim, astro-mhd/pt, miranda3d, turbulence, wave, hurricane), 8 time series, 8 observation images/cubes, 7 TPC database tables; f32/f64, 24 MB to 1.8 GB | mixed: grid 15, table 10, series 5, list 3 | repo has no license; data keep their sources' terms (UCI CC BY 4.0, Poly Haven CC0, NASA MAST/IRSA, Kaggle terms; jane-street is Kaggle competition data with restrictive rules; TPC data come from TPC generators) | Google Drive, one raw file per set (file ids in the README) | yes (direct-download URL; worked for one file when checked) | **catalogued** (`fcbench`), checksums on first fetch |
| **LFZip** evaluation (Chandak et al., DCC 2020) | 6 univariate sensor series (acc, gyr, gas, pow, ppg, dna), 0.5M-3.5M f32 each | series | repo MIT; data from UCI (CC BY 4.0) and a nanopore run | `.npy` in the GitHub repo | yes | **catalogued** (`lfzip`), fetched and verified end to end |
| **UCR Time Series Classification Archive 2018** (Dau et al.) | 128 univariate datasets, train/test TSV, many short series each; 11 variable-length and 4 with missing values | series (collections of short series) | free for research; cite the archive; the zip is password-protected (password in the archive's briefing document) | `UCRArchive_2018.zip` from cs.ucr.edu, or per-dataset zips on Zenodo (tsml, `.ts` format) | yes (zip password needed) | not catalogued yet: needs your preprocessing (z-normalize each series, concatenate, f32) as a fetch recipe, and a rule for the NaN-padded/variable-length sets |
| **Open SciVis Datasets** (klacansky.com) | 55 volumes, 10 of them float (miranda 1024^3, magnetic reconnection, hcci_oh, jicf_q, duct, turbulence, truss CT, dns 966 GB, isotropic/rotstrat 4096^3) | grid | per dataset (acknowledgement listed); free to use with citation | raw files over HTTP, sha512 published; OME-Zarr copies on AWS Open Data | yes | **catalogued** (`openscivis`, float only) |
| **Burtscher FPdouble/FPsingle** (Texas State) | 13 double, 13 single 1D sets (msg_*, num_*, obs_*) | list | no license; acknowledge the page and cite the FPC papers | `*.trace.fpc`, compressed with FPC | needs the FPC decompressor | not catalogued; msg-bt, num-brain, num-control are in `fcbench` as raw |
| **Knorr, Thoman, Fahringer**, "Datasets for Benchmarking Floating-Point Compressors" (arXiv 2011.02849; ndzip) | 23 sets: Burtscher msg, audio, sensor TS, HDR, astronomy images, rsim, astro_mhd/pt, wave, Open SciVis volumes, Red Sea | mixed | per source | dps.uibk.ac.at plus original sources | partly | not catalogued: mostly overlaps FCBench and Open SciVis |
| **OpenSDC-Bench** (opensdc-org/OpenSDC-Bench) | SDRBench subset: NYX 6, CESM 77, Hurricane 20, Miranda small 7, SCALE-LETKF 12 (JHTDB distribution deferred) | grid | upstream terms | via SDRBench / Hugging Face | yes | covered by `sdrbench` (same files and checksums) |
| **JHTDB** (Johns Hopkins Turbulence DB) | DNS of isotropic, channel, MHD, mixing turbulence, up to 8192^3 x time | grid | free for research, cite | cutout web service / pyJHTDB / Giverny; needs an auth token (free on request) | yes, per cutout, rate-limited | not catalogued: no fixed files; would need a cutout recipe (region, variable, step) |
| **ERA5 / climate** | ERA5 reanalysis (hourly, 0.25 deg, 37 levels); CMIP6, CESM-LENS, E3SM on AWS/GCS | grid | ERA5: Copernicus licence (CC BY 4.0); CMIP6 per model, mostly CC BY | CDS API (account, licence acceptance), or public Zarr: ARCO-ERA5 on Google Cloud (`gcp-public-data-arco-era5`, reachable even from this sandbox), CMIP6/LENS Zarr on AWS/GCS | yes | not catalogued: needs a `zarr` format (variable + index crop, like netCDF here); good next source for real multi-D climate data |
| Time-series DB compressors (Gorilla, Chimp, Elf, ALP) | city temperature, stocks, IoT and other 1D double series | series | mostly Kaggle / public CSVs | per paper repo | partly | not surveyed in detail; FCBench covers several (citytemp, gas-price, nyc-taxi) |

Not done, by design (catalog and survey only): no new experiments, and no zarr, JHTDB or UCR
fetch recipes yet.
