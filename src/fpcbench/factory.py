"""Presets, overrides, and building compressors from experiment specs.

A compressor spec in an experiment file is one of::

    {preset: pqe/lorenzo-linear-huffman-zstd, override: {quantizer.bins: 1024}}
    {pqe: {predictor: {type: lorenzo, order: 2}, coder: {type: fixed}}}
    {pressio: {compressor_id: sz3, compressor_config: {...}}}

Presets are named, versioned starting points; the stored config is always the
fully resolved one, so a preset plus overrides hashes the same as the
equivalent explicit config.
"""

from __future__ import annotations

import copy
from typing import Any, Mapping

from fpcbench.compressor import Compressor

PQE_PRESETS: dict[str, dict[str, Any]] = {
    # SZ-style: Lorenzo + linear quantizer + Huffman + zstd
    "pqe/lorenzo-linear-huffman-zstd": {
        "predictor": {"type": "lorenzo", "order": 1},
        "quantizer": {"type": "linear", "bins": 65536},
        "traversal": {"type": "hyperplane"},
        "coder": {"type": "huffman"},
        "lossless": {"type": "zstd", "level": 3},
    },
    "pqe/lorenzo-linear-huffman": {
        "predictor": {"type": "lorenzo", "order": 1},
        "quantizer": {"type": "linear", "bins": 65536},
        "traversal": {"type": "hyperplane"},
        "coder": {"type": "huffman"},
        "lossless": {"type": "none"},
    },
    # SZ3 interpolation-only (ALGO_INTERP, v3.4 defaults: cubic, direction 0, anchors
    # 32/128/4096, level-wise bound alpha 1.25 beta 2), computed in the field's dtype
    # as SZ3 does (same codes as SZ3), codes in visiting order, Huffman + zstd.
    "pqe/interp-sz3-huffman-zstd": {
        "predictor": {"type": "interp", "method": "cubic", "precision": "field"},
        "quantizer": {"type": "linear", "bins": 65536},
        "traversal": {"type": "interpolation", "code_order": "traversal"},
        "bound_policy": {"type": "interp_levelwise", "alpha": 1.25, "beta": 2.0},
        "coder": {"type": "huffman"},
        "lossless": {"type": "zstd", "level": 3},
    },
    # No entropy coder: fixed-width codes straight into zstd
    "pqe/lorenzo-linear-zstd": {
        "predictor": {"type": "lorenzo", "order": 1},
        "quantizer": {"type": "linear", "bins": 65536},
        "traversal": {"type": "hyperplane"},
        "coder": {"type": "fixed"},
        "lossless": {"type": "zstd", "level": 3},
    },
}


def apply_overrides(cfg: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """Apply dotted-key overrides, e.g. ``{"quantizer.bins": 1024}``.

    Setting ``<slot>.type`` (or replacing ``<slot>`` with a mapping that has a
    different type) drops the old component's parameters.
    """
    out = copy.deepcopy(dict(cfg))
    # type changes first, so parameters given alongside them survive
    items = sorted(overrides.items(), key=lambda kv: (not kv[0].endswith(".type"), kv[0]))
    for key, value in items:
        parts = key.split(".")
        if len(parts) == 2 and parts[1] == "type":
            if out.get(parts[0], {}).get("type") != value:
                out[parts[0]] = {"type": value}
            continue
        node = out
        for p in parts[:-1]:
            nxt = node.get(p)
            if not isinstance(nxt, dict):
                raise KeyError(f"override {key!r}: {p!r} is not a component")
            node = nxt
        node[parts[-1]] = copy.deepcopy(value)
    return out


def pqe_config_from_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    if "preset" in spec:
        name = spec["preset"]
        try:
            base = PQE_PRESETS[name]
        except KeyError:
            raise KeyError(f"unknown preset {name!r}; known: {sorted(PQE_PRESETS)}") from None
        return apply_overrides(base, spec.get("override", {}))
    if "pqe" in spec:
        return apply_overrides(spec["pqe"], spec.get("override", {}))
    raise ValueError(f"compressor spec needs one of preset/pqe/pressio: {dict(spec)!r}")


def resolve_compressor_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Resolved config of a compressor spec without instantiating it
    (so experiments with LibPressio compressors can be hashed anywhere)."""
    if "pressio" in spec:
        from fpcbench.backends.pressio import resolve_spec

        return resolve_spec(spec["pressio"])
    from fpcbench.pqe.pipeline import PQEPipelineConfig

    return PQEPipelineConfig.model_validate(pqe_config_from_spec(spec)).resolved()


def make_compressor(spec: Mapping[str, Any], **kwargs: Any) -> Compressor:
    spec = dict(spec)
    if "pressio" in spec:
        from fpcbench.backends.pressio import PressioCompressor

        return PressioCompressor(spec["pressio"], name=spec.get("name"))

    from fpcbench.pqe.pipeline import PQEPipeline

    cfg = pqe_config_from_spec(spec)
    name = spec.get("name") or spec.get("preset")
    if name and spec.get("override") and "name" not in spec:
        name += "[" + ",".join(f"{k}={v}" for k, v in sorted(spec["override"].items())) + "]"
    return PQEPipeline(cfg, name=name, **kwargs)
