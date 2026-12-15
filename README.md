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

LibPressio's Python bindings are **optional** and not on PyPI. Build them with
Spack (e.g. `libpressio@1.0.6 +python +sz3 +zfp` from
[robertu94/spack_packages](https://github.com/robertu94/spack_packages)) and
`pip install -e .` into that environment's Python. Without them, everything
except `pressio:` compressors works, and their tests are skipped.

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
fpcbench merge all.sqlite shard-*.sqlite        # combine per-worker databases
```

The runner refuses to start with uncommitted changes in this checkout;
`--allow-dirty` runs anyway and stores the full diff.

## Layout

| Module | What |
|---|---|
| `fpcbench/compressor.py`, `errorbound.py` | `Compressor` protocol, `Encoded`, `ErrorBound` |
| `fpcbench/registry.py` | `@register(kind, name, backend=...)`, spec resolution with defaults and `schema_version` |
| `fpcbench/hashing.py` | canonical JSON (floats as `float.hex`), config/array/file hashes |
| `fpcbench/factory.py` | presets, dotted-key overrides, `make_compressor` |
| `fpcbench/pqe/` | types, `PQLoop`, Lorenzo, linear quantizer, traversals, bound policies, Huffman/fixed coders, zstd/zlib, `PQEPipeline`, `PQStats` hook |
| `fpcbench/backends/pressio.py` | LibPressio adapter (**stub: untested against a real build**) |
| `fpcbench/provenance/` | `schema.sql`, `ProvenanceStore`, code/environment/build capture |
| `fpcbench/runner.py`, `cli.py` | experiment model, runner, CLI |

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
