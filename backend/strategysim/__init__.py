"""Strategy what-if simulator engine. Plain Python: no web framework imports."""
from .engine import Stint, StrategyError, real_stints, simulate
from .model import RaceData, RaceModel
from .quality import build_model

__all__ = ["Stint", "StrategyError", "real_stints", "simulate", "RaceData", "RaceModel", "build_model"]
