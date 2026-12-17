"""PQE (predictor / quantizer / entropy coder) components, NumPy reference backend."""

from fpcbench.pqe import bounds, coders, interpolation, l2, lossless, predictor, quantizer, scan, state, traversal  # noqa: F401  (registration)
from fpcbench.pqe.hooks import PQStats
from fpcbench.pqe.loop import LoopHook, PQLoop
from fpcbench.pqe.pipeline import PQEPipeline, PQEPipelineConfig
from fpcbench.pqe.types import OUTLIER, Bitstream, Bound, Field, QuantCodes, Stage, StageContext, Wave

__all__ = [
    "OUTLIER",
    "Bitstream",
    "Bound",
    "Field",
    "LoopHook",
    "PQEPipeline",
    "PQEPipelineConfig",
    "PQLoop",
    "PQStats",
    "QuantCodes",
    "Stage",
    "StageContext",
    "Wave",
]
