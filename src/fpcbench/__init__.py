"""fpcbench: a reproducible benchmark framework for lossy floating-point compressors."""

__version__ = "0.1.0"

from fpcbench.errorbound import ErrorBound
from fpcbench.compressor import Compressor, Encoded

__all__ = ["ErrorBound", "Compressor", "Encoded", "__version__"]
