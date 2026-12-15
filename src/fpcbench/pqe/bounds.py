"""Bound policies turn the global absolute bound into per-wave / per-point bounds."""

from __future__ import annotations

from abc import ABC, abstractmethod

from pydantic import Field as PydField

from fpcbench.pqe.predictor import PaddedBuffer, PredictorState
from fpcbench.pqe.types import Bound, Wave
from fpcbench.registry import Component, ComponentConfig, register


class BoundPolicy(Component, ABC):
    """May read reconstructed values (the decoder can recompute them), never originals."""

    @abstractmethod
    def bound(self, wave: Wave, recon: PaddedBuffer, state: PredictorState, eb_abs: float) -> Bound: ...


class UniformConfig(ComponentConfig):
    scale: float = PydField(1.0, gt=0.0, le=1.0, description="fraction of the global bound to use")


@register("bound_policy", "uniform")
class UniformBound(BoundPolicy):
    """Same symmetric bound everywhere (``scale * eb_abs``)."""

    Config = UniformConfig
    cfg: UniformConfig

    def bound(self, wave, recon, state, eb_abs):
        b = self.cfg.scale * eb_abs
        return Bound(lo=b, hi=b)
