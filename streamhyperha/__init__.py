"""StreamHyperHA: causal information retention across homophily regimes."""

from .data import DATASETS, EventStream, resolve_dataset
from .model import StreamHyperHA, VARIANTS

__all__ = ["DATASETS", "EventStream", "StreamHyperHA", "VARIANTS", "resolve_dataset"]
__version__ = "1.0.0"
