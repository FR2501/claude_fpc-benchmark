"""A stand-in for LibPressio's high-level ``libpressio`` Python module.

Mirrors the surface the adapter uses (constructor signature, get_options,
get_compile_config, set_options, encode/decode, PressioMetrics) so the
adapter's logic is tested without a Spack build. The "compressor" is a
uniform scalar quantizer with an abs bound, serialized with numpy.
"""

from __future__ import annotations

import io
import types

import numpy as np

_COMPRESSORS = {
    # id: (accepts pressio:abs, extra options)
    "fakesz": (True, {"fakesz:mode": 0}),
    "fakeprec": (False, {"fakeprec:prec": 16}),
}


def supported_compressors():
    return list(_COMPRESSORS)


class PressioException(Exception):
    pass


class PressioCompressor:
    def __init__(self, compressor_id="noop", early_config={}, compressor_config={}, name=""):
        if compressor_id not in _COMPRESSORS:
            raise PressioException(f"non existent compressor {compressor_id}")
        self.id = compressor_id
        has_abs, extra = _COMPRESSORS[compressor_id]
        self.opts = dict(extra)
        if has_abs:
            self.opts["pressio:abs"] = 1e-6
        self.opts["pressio:nthreads"] = 1
        # like LibPressio, unknown keys are silently dropped by set_options
        self.opts.update({k: v for k, v in compressor_config.items() if k in self.opts})
        self.calls = []

    def get_options(self):
        return dict(self.opts)

    def get_compile_config(self):
        return {"pressio:version": "1.2.3", "pressio:version_major": 1, "pressio:version_minor": 2,
                "pressio:version_patch": 3, "pressio:version_epoch": 0, "pressio:prefix": self.id}

    def set_options(self, config):
        self.calls.append(dict(config))
        for k, v in config.items():
            if k in self.opts:
                self.opts[k] = v

    def encode(self, buf, out=None):
        eb = self.opts.get("pressio:abs", 1e-6)
        q = np.rint(buf.astype(np.float64) / (2 * eb)).astype(np.int64)
        f = io.BytesIO()
        np.savez(f, q=q, eb=np.float64(eb))
        return np.frombuffer(f.getvalue(), dtype=np.uint8)

    def decode(self, buf, out=None):
        z = np.load(io.BytesIO(np.asarray(buf, dtype=np.uint8).tobytes()))
        y = (z["q"] * 2 * float(z["eb"])).astype(out.dtype)
        out[...] = y.reshape(out.shape)
        return out


class PressioMetrics:
    def __init__(self, ids, early_config, metrics_config, name):
        self.ids = ids

    def evaluate(self, input=None, compressed=None, output=None):
        assert isinstance(compressed, bytes)
        d = input.astype(np.float64) - output.astype(np.float64)
        return {"error_stat:max_error": float(np.abs(d).max()), "size:compressed_size": len(compressed)}


def install(monkeypatch):
    """Make ``import libpressio`` / ``import pressio`` return the fakes."""
    import sys

    mod = types.ModuleType("libpressio")
    for k, v in globals().items():
        if k in ("supported_compressors", "PressioCompressor", "PressioMetrics", "PressioException"):
            setattr(mod, k, v)
    low = types.ModuleType("pressio")
    low.version = lambda: b"1.0.6"
    monkeypatch.setitem(sys.modules, "libpressio", mod)
    monkeypatch.setitem(sys.modules, "pressio", low)
    return mod
