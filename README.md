# fpcbench

A reproducible benchmark framework for lossy floating-point compressors.

- **One interface** (`fpcbench.Compressor`) for our own PQE pipelines and for
  external compressors through [LibPressio](https://github.com/robertu94/libpressio).
- **PQE stages** as pluggable components. Prediction and quantization run in one
  closed loop (`PQLoop`) because predictors read reconstructed values; a
  `BoundPolicy` sets per-wave/per-point bounds, and a `StateCodec` codes
  predictor side information, which is always counted in the compressed size.
- **Provenance** in SQLite: content hashes for every input file and array, git
  commit plus diff of this code, compressor versions and shared-library hashes,
  machine environment, and canonical config hashes.

Design doc: see the project's "architecture and provenance design" document.

## Install

```bash
pip install -e '.[dev]'
pytest
```

LibPressio's Python bindings are **optional** and not on PyPI. Without them,
everything except `pressio:` compressors works, and their tests are skipped.
To get them, follow the next section.

## Installing LibPressio with Spack

[Spack](https://spack.io) builds LibPressio, its compressors and the Python
bindings from source, with one compiler and one set of library versions. The
newest LibPressio (1.0.6) and the most compressor plugins are in the author's
package repository,
[robertu94/spack_packages](https://github.com/robertu94/spack_packages); Spack's
builtin recipe is older. A few of those recipes need fixes on current
toolchains (GCC 15+, SWIG 4.3+, Python 3.14). They live in a small recipe
overlay in this repository, [`spack/repo`](spack/repo/spack_repo/fpcbench/README.md),
and [`spack/spack.yaml`](spack/spack.yaml) registers both the overlay and a
pinned robertu94 commit, so neither needs a manual `spack repo add`.

**One command:** `scripts/setup-spack-env.sh` does every step below and is safe
to re-run. Expect the first build to take a while (an hour or more with MGARD
on a laptop), since everything is compiled.

```bash
scripts/setup-spack-env.sh              # Spack in ~/spack, venv in ./.venv
source .venv/bin/activate
pytest tests/test_pressio.py            # now runs instead of skipping
```

After a `git pull` that changed `spack/spack.yaml` or the overlay, run the
script again: it recreates the environment when `spack.yaml` changed and only
rebuilds what is new. It ends with `scripts/check-libpressio.py`, which fails
if any of the enabled compressors (qoz, sz3, zfp, mgard, szx, fpzip,
bit_grooming) is missing from `libpressio.supported_compressors()`.

Tested so far on Manjaro with Spack 1.2.2, GCC 16.2.1 and Python 3.14 (by
hand, with the fixes now in the overlay), and in CI on Ubuntu (see
`.github/workflows/spack-build.yml`).

### Step by step

Prerequisites: C, C++ **and Fortran** compilers, `git`, `make`, `patch`,
`python3` and `curl`. Fortran is needed because Spack's `zfp` recipe always
requires a Fortran compiler, even when ZFP's Fortran bindings are off.

| Distribution | Command |
|---|---|
| Arch, Manjaro | `sudo pacman -S --needed base-devel git curl python gcc-fortran` |
| Debian, Ubuntu | `sudo apt install build-essential git curl python3 patch gfortran` |
| Fedora, RHEL, Rocky | `sudo dnf install gcc gcc-c++ make patch git curl python3 gcc-gfortran` |

Install gfortran from the same GCC version as your C compiler (`gcc --version`
and `gfortran --version` should match). Distribution packages do this
automatically.

1. **Get Spack** (1.x). Spack fetches its builtin packages on first use.

   ```bash
   git clone -c feature.manyFiles=true --depth=2 --branch=v1.2.2 \
       https://github.com/spack/spack.git ~/spack
   . ~/spack/share/spack/setup-env.sh
   echo '. ~/spack/share/spack/setup-env.sh' >> ~/.bashrc   # spack in every new shell
   spack compiler find
   ```

   `spack` is a shell function, not a binary on your `PATH`: every new shell
   needs that `setup-env.sh` line, hence the `.bashrc` entry.

2. **Package repositories** need no step of their own: `spack/spack.yaml`
   lists the overlay in `spack/repo` and robertu94/spack_packages at a fixed
   commit (Spack clones it on first use). If you added robertu94 by hand
   earlier, you can leave it; the environment's entry of the same name wins.
   Check with `spack -e fpcbench repo list` after step 3: `fpcbench` comes
   first, then `robertu94`, then `builtin`.

3. **Create the environment** from [`spack/spack.yaml`](spack/spack.yaml), tell
   it to reuse your system's build tools, and build it.

   ```bash
   spack env create fpcbench spack/spack.yaml
   spack -e fpcbench external find --not-buildable tar
   spack -e fpcbench external find cmake gmake autoconf automake libtool m4 pkgconf \
       perl gawk sed grep gzip diffutils findutils git
   spack -e fpcbench concretize -f      # resolve versions; writes spack.lock
   spack -e fpcbench install -j $(nproc)
   ```

   The `external find` lines are optional but recommended. Without them,
   Spack compiles its own copies of tar, cmake, perl and so on. That is
   slower, and on rolling distributions such as Arch or Manjaro some old tool
   versions no longer compile (see Troubleshooting). Build tools do not end up
   in the compressors' code. Externals are recorded in `spack.yaml` and
   `spack.lock` like everything else.

   Each compressor is a variant of `libpressio`, all off by default. The file
   enables `+python +json +openmp +sz3 +qoz +zfp +mgard +szx +fpzip
   +bitgrooming` and turns off `~sz` and `~digitrounding` (see
   Troubleshooting). Remove a variant if it fails to build on your
   system, or add more from `spack info libpressio` (for example `+cusz` with
   `+cuda`, `+ndzip`, `+hdf5`, `+netcdf`). Two known conflicts: `+mgardx` with
   `+szauto`, and CUDA builds of a compressor require `+cuda` on libpressio.
   SPERR and TTHRESH are separate packages (`libpressio-sperr`,
   `libpressio-tthresh`), commented out in the file. How the Python bindings
   load them still needs to be checked.

4. **Check the bindings** with the environment's own Python.

   ```bash
   VIEW=$(spack location -e fpcbench)/.spack-env/view
   $VIEW/bin/python scripts/check-libpressio.py
   ```

5. **Install fpcbench in a virtualenv** on top of Spack's Python, so it sees
   Spack's numpy and libpressio but keeps pip packages out of the Spack tree.

   ```bash
   $VIEW/bin/python -m venv --system-site-packages .venv
   # The venv only sees the Python package's own prefix, not the view, so
   # point it at the view's site-packages explicitly:
   PYV=$($VIEW/bin/python -c 'import sys; print("%d.%d" % sys.version_info[:2])')
   echo "$VIEW/lib/python$PYV/site-packages" > .venv/lib/python$PYV/site-packages/fpcbench-spack-view.pth
   echo "export FPCBENCH_SPACK_ENV=$(spack location -e fpcbench)" >> .venv/bin/activate
   source .venv/bin/activate
   pip install -c <($VIEW/bin/python -c 'import numpy; print("numpy==" + numpy.__version__)') -e '.[dev,plot,netcdf]'
   python -c "import numpy; print(numpy.__file__)"   # must point into the Spack view
   ```

   Do not let pip replace numpy: libpressio's extension was compiled against
   Spack's numpy. If numpy's path above is inside `.venv`, run
   `pip uninstall numpy`.

   Alternative without a venv: `spack env activate fpcbench` and
   `pip install --user -e .`. The venv keeps things separate and is easier to
   delete.

### What gets recorded

The `spack.lock` next to the environment (`spack location -e fpcbench`) pins
every package version, variant, compiler and build hash. The runner looks for
it through `SPACK_ENV` (set by `spack env activate`) or `FPCBENCH_SPACK_ENV`
(set by the venv's activate script, above). It stores the lock's SHA-256 in
`environment.spack_lock_sha256` and the full text in `environment.details`.
Each compressor's `pressio:version*` keys, compile config, and the SHA-256 of
each loaded LibPressio shared library go in the `build` table. To share an
exact setup, copy `spack.lock` and run `spack env create fpcbench spack.lock`
elsewhere.

### Troubleshooting

#### Recipe fixes in the overlay

These were found on Manjaro (Spack 1.2.2, GCC 16.2.1, Python 3.14) and are
applied automatically by the overlay in `spack/repo` or by `spack/spack.yaml`.
They are listed here so you recognize the errors if the overlay is missing
(check `spack -e fpcbench repo list`) or a newer version brings them back.
Each could be upstreamed to robertu94/spack_packages (or spack-packages for
builtin recipes) once tested on more machines.

| Symptom | Cause | Fix (where) |
|---|---|---|
| `digitrounding` CMake configure fails, `SPACK_CXX` not set | recipe declares only a C dependency | `depends_on("cxx")` (overlay); also `~digitrounding` by default in `spack.yaml` because the build is untested |
| `py-numcodecs@0.16.6:` cannot be satisfied | libpressio 1.0.6 `+python` needs it; builtin only has 0.16.5 and `main` | adds the 0.16.6 release (overlay). `@main` would also need `py-meson-python`, which the overlay adds too |
| `sz@2.1.13` fetch fails, mirror 404 | robertu94's recipe pins a commit that was removed from GitHub | `~sz` in `spack.yaml` (SZ2 is only the legacy baseline) |
| CMake can't find QoZ although `+qoz` | libpressio's `qoz` dependency only covers `@:1.0.5` | `depends_on("qoz@2025.06.08:", when="@1.0.6:+qoz")` (overlay) |
| `QoZ_VER_MAJOR` undeclared in libpressio's `qoz.cc` | QoZ 2023.11.07 (robertu94 fork) predates those macros | adds QoZ `2025.06.08` from szcompressor/QoZ, commit `a506cb0` (overlay) |
| QoZ: `uint32_t`/`std::array` not declared on GCC 15+ | missing `<cstdint>`/`<array>` includes | QoZ recipe adds `-include cstdint -include array` to its C++ flags (overlay) |
| libpressio Python wrapper: `SWIG_Python_AppendOutput` called with too few arguments | SWIG 4.3 changed that function | `swig@:4.2` (resolves to 4.1.1) for libpressio `@:1.0.6+python` (overlay) |

Doing it by hand instead: `spack edit <package>` opens a recipe in `$EDITOR`
(set it first, e.g. `export EDITOR=nano`). To change specs of an environment,
edit its file with `spack -e fpcbench config edit`; `spack change` refuses
abstract specs. Keep all flags for one package on one spec line: two `qoz`
specs with different `cxxflags` make concretization fail.

#### Other problems

- `Only external, or concrete, compilers are allowed for the fortran language`:
  Spack found no Fortran compiler, and `zfp` needs one. Install gfortran (see
  the table above: `gcc-fortran` on Arch/Manjaro, `gfortran` on Debian/Ubuntu,
  `gcc-gfortran` on Fedora/RHEL), run `spack compiler find`, then
  `spack -e fpcbench concretize -f` again. `spack compiler list` should list
  your gcc, and `spack config get packages` should show a `fortran:` entry
  under it. The `concretizer:unify` hint in the message does not help here.
  A `centos7` tag on `clingo-bootstrap` in the same log is only Spack's
  prebuilt solver, not your system.
- A build tool fails to compile, for example `tar@1.35` with errors in
  `xattrs.c` about conflicting declarations from `/usr/include/sys/acl.h`:
  Spack builds tar with your system compiler, and its configure step picks up
  your system's (newer) ACL headers, which old tar sources do not match. You
  do not need Spack's tar at all. Use the system one:

  ```bash
  spack -e fpcbench external find --not-buildable tar
  spack -e fpcbench concretize -f && spack -e fpcbench install
  ```

  The same works for any other build tool that fails (cmake, perl, m4, ...):
  `spack -e fpcbench external find <name>`. If `external find` does not detect
  a tool, add it by hand to the environment's `spack.yaml`:

  ```yaml
  packages:
    tar:
      buildable: false
      externals:
      - spec: tar@1.35
        prefix: /usr
  ```

- `Warning: Error constructing repository '.../environments/fpcbench/repo/spack_repo/fpcbench': No repo.yaml found`
  when you run `spack env create fpcbench spack/spack.yaml` by hand: harmless.
  Spack reads the overlay's relative path once before rewriting it to an
  absolute one. `spack -e fpcbench repo list` then shows the overlay under
  this checkout. The setup script avoids the warning by passing an absolute
  path.
- `No module named '_bz2'` (or `_lzma`, `_zstd`) when importing libpressio:
  Spack's Python was built against an external `bzip2`/`xz`/`zstd` without
  headers. Don't list libraries in `external find` (the script no longer
  does); remove them from the environment's `packages:` section with
  `spack -e fpcbench config edit`, then `spack -e fpcbench concretize -f` and
  `spack -e fpcbench install`.
- `spack: command not found`: source `~/spack/share/spack/setup-env.sh` (and
  add it to `~/.bashrc`, see step 1).
- `spack info libpressio` shows version 0.99.x only: run it in the
  environment (`spack -e fpcbench info libpressio`); the robertu94 repository
  is registered by the environment, not globally.
- An environment created from an older `spack.yaml` lacks the overlay. Rerun
  `scripts/setup-spack-env.sh`, or `spack env rm fpcbench` and create it again.
- `ModuleNotFoundError: No module named 'libpressio'` in the venv, often
  together with pip downloading its own numpy: the venv does not see the
  Spack view's site-packages. `--system-site-packages` points at the Python
  package's store prefix, not the view, so the setup script writes
  `fpcbench-spack-view.pth` into the venv, removes a numpy that pip put into
  the venv, and pins numpy to the view's version. Rerunning the script fixes
  an existing `.venv`; by hand, see step 5.
- A compressor variant fails to build: drop it from `spack/spack.yaml`, then
  run `spack -e fpcbench concretize -f` and `spack -e fpcbench install` again.
  Report persistent failures upstream at robertu94/libpressio.
- Clusters: run `spack compiler find` after `module load` for the compiler you
  want, and consider `spack external find` to reuse system MPI and CUDA.

## Quick start

```python
import numpy as np
from fpcbench import ErrorBound
from fpcbench.factory import make_compressor

x = np.random.default_rng(0).standard_normal((64, 64, 64)).cumsum(0).cumsum(1).astype(np.float32)
c = make_compressor({"preset": "pqe/lorenzo-linear-huffman-zstd", "override": {"quantizer.bins": 1024}})
enc = c.compress(x, ErrorBound("rel", 1e-3))
y = c.decompress(enc)
print(x.nbytes / enc.nbytes, c.config_hash())
```

Experiments:

```bash
fpcbench list                                   # components and presets
fpcbench run examples/synthetic.yaml --db results.sqlite
fpcbench run ... --resume <experiment_id>       # skip runs that are already ok
fpcbench run ... --no-cache                     # recompute runs the store already has (see below)
fpcbench merge all.sqlite shard-*.sqlite        # combine per-worker databases
```

The runner refuses to start with uncommitted changes in this checkout;
`--allow-dirty` runs anyway and stores the full diff.

Input data come from catalogs in `datasets/` (all of SDRBench, FCBench, the LFZip
series, Open SciVis float volumes, xarray samples): `fpcbench data list --summary`,
`fpcbench data fetch <dataset> [fields]`. See [datasets/README.md](datasets/README.md)
for what each contains, field kinds (grid / particle / series / ...) and checksums.

### Reusing unchanged runs (cache)

Every `fpcbench run` creates a new experiment, but a run (one field x
compressor config x bound x repeat) that an earlier experiment in the same
store already computed is **copied instead of recomputed** when nothing it
depends on changed. So after a `git pull`, rerunning an experiment only
recomputes the runs the pull can have affected, and adding a bound or a
compressor to a YAML only computes the new runs.

A run is reused only if its *result key* matches exactly:

- input field content hash, resolved compressor config hash, bound mode and
  value, repeat, target-search settings, stage statistics on/off;
- build id (compressor and LibPressio versions, compile config, hashes of the
  loaded libraries; NumPy/zstd/libbsc versions for PQE), Python version, CPU
  architecture, Spack lock hash, thread-count environment variables;
- a **code fingerprint**: SHA-256 of the fpcbench source files the run can
  depend on, not the git commit. Every file counts except `report.py`,
  `cli.py`, `catalog.py` (input files are covered by the field hash) and the
  other compressor family: PQE runs ignore `backends/pressio.py`, LibPressio
  runs ignore `pqe/` and `backends/libbsc.py`. PQE components registered from
  outside the package add their own source file. Docs, experiment YAMLs,
  scripts and tests never count.

Timings also depend on the machine and on `-j/--threads-per-worker/--pin`
and the timing iterations. By default (`--cache full`) a run is only reused
if those match too, so reused timings are as valid as fresh ones. `--cache
results` also reuses runs computed elsewhere or with other execution
settings, but copies only sizes, errors and hashes, not timings.
`--no-cache` (alias `--force`, or `--cache off`) recomputes everything; the
next cached run can still use those results.

Reused runs are ordinary rows of the new experiment (reports work as usual),
and the `run_cache` table records for each one the run that computed it
(`source_run_id`), whether timings were copied, and the keys that were
compared (`cache_key`, `code_fingerprint` tables hold their full JSON).
`fpcbench report` says how many runs were reused. Only `ok` runs are reused;
errors, bound violations and missed targets are always recomputed.
`scripts/run-first-experiments.sh` takes `CACHE=full|results|off`.

### Parallel runs and timing

Runs are independent, so `fpcbench run` spreads them over worker processes:

```bash
fpcbench run exp.yaml --db r.sqlite             # default: one worker per physical core ($FPCBENCH_JOBS overrides)
fpcbench run exp.yaml --db r.sqlite -j all      # one per logical CPU (SMT siblings too)
fpcbench run exp.yaml --db r.sqlite -j 1        # serial, in-process: use for timing comparisons
fpcbench run exp.yaml --db r.sqlite -j 8 --pin --threads-per-worker 1
```

- Only the parent process writes the SQLite store (workers return finished
  rows), so there is one writer and no locking. Rows are written as runs
  finish, so `--resume` works after an interruption.
- Results do not depend on the worker count: sizes, hashes, errors and all
  content-addressed provenance (fields, configs, builds, code, environment,
  spec hash) are identical to a serial run (tested).
- Each field is loaded and hashed once in the parent and handed to workers as
  a copy-on-write memory map of a scratch `.npy` (next to the store, or in
  `$FPCBENCH_SCRATCH`; not `/tmp`, which is often RAM). Workers cache the
  last two fields and each compressor they build.
- Workers get `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and
  `NUMBA_NUM_THREADS` set to `--threads-per-worker` (default 1 when parallel)
  before anything is imported, so multithreaded compressors do not
  oversubscribe the machine. `--pin` binds each worker to one CPU, one per
  physical core.
- **Memory.** Runs are admitted only while their estimated peak memory fits a
  budget (`--mem-limit 24G` or `--mem-limit 60%`; default 80% of
  MemAvailable once the workers are up; `$FPCBENCH_MEM_LIMIT`). The estimate
  starts at 128 bytes per field value (measured: the NumPy PQE reference uses
  about 90 B/value while compressing, the error metrics about 57 B/value) and
  is raised to what runs of the same compressor actually peaked at. Big fields
  therefore run with fewer concurrent workers automatically. Each run's
  worker gets a data-segment cap (`RLIMIT_DATA`, 2x the estimate or +512 MiB,
  at most the budget), so a runaway run fails with a MemoryError in its own
  process, is retried once with twice the reservation, and is otherwise
  recorded as an error that `--resume` retries; a worker that dies is replaced
  and only its run is affected. Per run: `mem:peak_rss_bytes`,
  `mem:reserved_bytes`, `mem:worker_anon_bytes` (worker private memory before
  the run) and `mem:retained_bytes` (what the run left behind). The run ends
  with the largest run and any compressor whose runs leave memory behind.
- **Leaks.** Workers are replaced after `--max-runs-per-worker` runs
  (default 200) or once their private memory grew by 1 GiB, and use a fixed
  glibc mmap threshold so large temporaries are returned to the OS.
- Progress is `[done/total]` with the total fixed at the start; runs that are
  already done (resume), reused from the cache or unavailable count as done
  at once. The last line summarises computed / reused / already done.
- Every run records how it was executed as metrics `exec:workers`,
  `exec:threads_per_worker` (0 = library default), `exec:cpu` (-1 = not
  pinned) and `exec:concurrent` (runs in flight when it started); `fpcbench report` states them in the summary. Parallel timings
  share memory bandwidth, caches and boost clocks with the other workers, so
  for timing-critical experiments use `-j 1` or put `max_workers: 1` in the
  experiment YAML (not hashed; it caps `-j`).

## Layout

| Module | What |
|---|---|
| `fpcbench/compressor.py`, `errorbound.py` | `Compressor` protocol, `Encoded`, `ErrorBound` |
| `fpcbench/registry.py` | `@register(kind, name, backend=...)`, spec resolution with defaults and `schema_version` |
| `fpcbench/hashing.py` | canonical JSON (floats as `float.hex`), config/array/file hashes |
| `fpcbench/factory.py` | presets, dotted-key overrides, `make_compressor` |
| `fpcbench/pqe/` | types, `PQLoop`, Lorenzo, SZ3-style interpolation (`interpolation.py`), linear quantizer, traversals, bound policies, Huffman/fixed coders, zstd/zlib, `PQEPipeline`, `PQStats` hook |
| `fpcbench/backends/pressio.py` | LibPressio adapter (**stub: untested against a real build**) |
| `fpcbench/provenance/` | `schema.sql`, `ProvenanceStore`, code/environment/build capture |
| `fpcbench/runner.py`, `cli.py` | experiment model, runner, CLI |
| `fpcbench/catalog.py`, `datasets/` | dataset catalogs: manifests, download (archive or per-file mirror), checksums |
| `fpcbench/parallel.py` | worker count, thread caps, CPU pinning for parallel runs |

## Adding a component

```python
from pydantic import Field
from fpcbench.registry import ComponentConfig, register
from fpcbench.pqe.predictor import Predictor

class MyConfig(ComponentConfig):
    schema_version = 1          # bump when a field changes meaning
    alpha: float = Field(0.5, ge=0, le=1)

@register("predictor", "mine")
class MyPredictor(Predictor):
    Config = MyConfig
    def stencil(self, ndim): ...           # offsets read; checked against the traversal
    def predict(self, recon, wave, state): ...
```

A faster implementation registers under the same name with
`backend="numba"` (or `"cpp"`), reuses the config, and must be bit-identical
to the reference backend.
