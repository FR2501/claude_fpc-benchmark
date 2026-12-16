"""PQEPipeline: transforms -> PQLoop -> entropy coder -> lossless, as a Compressor."""

from __future__ import annotations

from typing import Any, ClassVar, Mapping, Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict
from pydantic import Field as PydField

import fpcbench
from fpcbench import registry
from fpcbench.compressor import Encoded
from fpcbench.errorbound import ErrorBound
from fpcbench.hashing import config_hash
from fpcbench.pqe.container import Header, pack_header, pack_sections, unpack_header, unpack_sections
from fpcbench.pqe.loop import LoopHook, PQLoop
from fpcbench.pqe.types import Bitstream, Field, StageContext

Spec = dict[str, Any]

#: Order of the single-component slots; also their position in ``pipeline_stage``.
SLOTS = ("predictor", "quantizer", "traversal", "bound_policy", "state_codec", "coder", "lossless")


class PQEPipelineConfig(BaseModel):
    """Which component fills each slot. Each slot is a spec ``{"type": name, **params}``."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    schema_version: ClassVar[int] = 1

    transforms: tuple[Spec, ...] = ()
    predictor: Spec = PydField(default_factory=lambda: {"type": "lorenzo"})
    quantizer: Spec = PydField(default_factory=lambda: {"type": "linear"})
    traversal: Spec = PydField(default_factory=lambda: {"type": "hyperplane"})
    bound_policy: Spec = PydField(default_factory=lambda: {"type": "uniform"})
    state_codec: Spec = PydField(default_factory=lambda: {"type": "none"})
    coder: Spec = PydField(default_factory=lambda: {"type": "huffman"})
    lossless: Spec = PydField(default_factory=lambda: {"type": "zstd"})

    def resolved(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "component": "pqe_pipeline",
            "schema_version": self.schema_version,
            "transforms": [registry.resolve("transform", t) for t in self.transforms],
        }
        for slot in SLOTS:
            out[slot] = registry.resolve(slot, getattr(self, slot))
        return out


class PQEPipeline:
    """A composed PQE compressor. Implements :class:`fpcbench.Compressor`.

    ``backend`` selects implementations per component (falls back to
    ``reference``); it is not part of the config hash because backends must be
    bit-identical.
    """

    def __init__(
        self,
        cfg: PQEPipelineConfig | Mapping[str, Any] | None = None,
        *,
        backend: str = registry.REFERENCE,
        hooks: Sequence[LoopHook] = (),
        debug: bool = False,
        name: str | None = None,
    ):
        if cfg is None:
            cfg = PQEPipelineConfig()
        elif not isinstance(cfg, PQEPipelineConfig):
            cfg = PQEPipelineConfig.model_validate(dict(cfg))
        self.cfg = cfg
        self.backend = backend
        self._resolved = cfg.resolved()
        self._hash = config_hash(self._resolved)
        self.name = name or "pqe:" + "-".join(
            self._resolved[s]["type"] for s in ("predictor", "quantizer", "coder", "lossless")
        )
        self.transforms = [registry.build("transform", t, backend) for t in cfg.transforms]
        comps = {slot: registry.build(slot, getattr(cfg, slot), backend) for slot in SLOTS}
        self.coder = comps["coder"]
        self.lossless = comps["lossless"]
        self.loop = PQLoop(
            predictor=comps["predictor"],
            quantizer=comps["quantizer"],
            traversal=comps["traversal"],
            bound_policy=comps["bound_policy"],
            state_codec=comps["state_codec"],
            hooks=hooks,
            debug=debug,
        )

    # -- Compressor protocol ---------------------------------------------
    def config(self) -> dict[str, Any]:
        return self._resolved

    def config_hash(self) -> str:
        return self._hash

    def stage_configs(self) -> list[tuple[str, dict[str, Any]]]:
        """(slot, resolved spec) in pipeline order, for the ``pipeline_stage`` table."""
        out = [("transform", t) for t in self._resolved["transforms"]]
        out += [(slot, self._resolved[slot]) for slot in SLOTS]
        return out

    def versions(self) -> dict[str, Any]:
        v: dict[str, Any] = {"fpcbench": fpcbench.__version__, "numpy": np.__version__, "backend": self.backend}
        v.update(self.lossless.versions())
        return v

    def compress(self, x: np.ndarray, eb: ErrorBound) -> Encoded:
        return self._compress(x, eb)[0]

    def compress_with_reconstruction(self, x: np.ndarray, eb: ErrorBound) -> tuple[Encoded, np.ndarray]:
        """Compress and also return what :meth:`decompress` will produce, without
        decoding (the closed loop already computed it). Used by bound searches,
        where the pure-Python Huffman decoder would dominate the run time.
        Falls back to a real decode when transforms are present."""
        enc, recon = self._compress(x, eb)
        if self.transforms:
            return enc, self.decompress(enc)
        return enc, recon

    def _compress(self, x: np.ndarray, eb: ErrorBound) -> tuple[Encoded, np.ndarray]:
        x = np.asarray(x)
        if x.dtype not in (np.float32, np.float64):
            raise TypeError(f"PQEPipeline expects float32/float64, got {x.dtype}")
        if eb.mode == "pw_rel":
            raise NotImplementedError("pw_rel needs a log transform stage (not in v1)")
        x = np.ascontiguousarray(x.astype(x.dtype.newbyteorder("="), copy=False))
        eb_abs = eb.to_abs(x)
        ctx = StageContext(shape=x.shape, dtype=x.dtype, eb_abs=eb_abs)
        f = Field(data=x)
        for t in self.transforms:
            f = t.forward(f, ctx)
        q = self.loop.forward(f, ctx)
        bs = self.coder.forward(q, ctx)
        sections = {"codes": bs.data, **bs.side_info}
        header = pack_header(Header(shape=x.shape, dtype=x.dtype, eb_abs=eb_abs, config_hash=self._hash))
        body = self.lossless.compress(pack_sections(sections))
        sizes = {f"bytes:{k}": len(v) for k, v in sections.items()}
        sizes["bytes:header"] = len(header)
        enc = Encoded(payload=header + body, shape=x.shape, dtype=x.dtype, sections=sizes)
        return enc, self.loop.last_reconstruction

    def decompress(self, enc: Encoded | bytes) -> np.ndarray:
        payload = enc.payload if isinstance(enc, Encoded) else enc
        h, off = unpack_header(payload)
        if h.config_hash != self._hash:
            raise ValueError("payload was produced by a different pipeline config")
        ctx = StageContext(shape=h.shape, dtype=h.dtype, eb_abs=h.eb_abs)
        sections = unpack_sections(self.lossless.decompress(payload[off:]))
        codes = sections.pop("codes")
        q = self.coder.inverse(Bitstream(data=codes, side_info=sections), ctx)
        f = self.loop.inverse(q, ctx)
        for t in reversed(self.transforms):
            f = t.inverse(f, ctx)
        return f.data
