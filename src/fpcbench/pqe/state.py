"""Codecs for predictor side information (coefficients, weights, latents)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from fpcbench.pqe.predictor import PredictorState
from fpcbench.registry import Component, register


class StateCodec(Component, ABC):
    """Encodes predictor state, possibly lossily. The encoder predicts with the
    round-tripped state so that encoder and decoder agree bit for bit."""

    @abstractmethod
    def encode(self, state: PredictorState) -> bytes: ...

    @abstractmethod
    def decode(self, data: bytes) -> PredictorState: ...

    def roundtrip(self, state: PredictorState) -> PredictorState:
        return self.decode(self.encode(state))


@register("state_codec", "none")
class NullStateCodec(StateCodec):
    """For stateless predictors. Refuses non-empty state, so a stateful predictor
    cannot silently lose its side information."""

    def encode(self, state):
        if state is not None:
            raise ValueError("predictor has state; configure a state_codec for it")
        return b""

    def decode(self, data):
        if data:
            raise ValueError("unexpected predictor state bytes")
        return None
