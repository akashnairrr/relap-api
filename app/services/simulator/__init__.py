"""ReLap simulator engine. Plain Python: no web framework imports."""

from .engine import Stint, StrategyError, real_stints, simulate
from .model import LOADER_VERSION, NonStarter, RaceData, RaceModel
from .quality import build_model, timing_doubts

__all__ = [
    "LOADER_VERSION",
    "NonStarter",
    "RaceData",
    "RaceModel",
    "Stint",
    "StrategyError",
    "build_model",
    "real_stints",
    "simulate",
    "timing_doubts",
]
