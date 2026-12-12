# Minimal stubs for the parts of FastF1 that ReLap uses. FastF1 ships no type hints.
from typing import Literal

import pandas as pd

from .core import Session

__version__: str

class Cache:
    @classmethod
    def enable_cache(cls, cache_dir: str) -> None: ...

def get_session(year: int, gp: int | str, identifier: str) -> Session: ...
def get_event_schedule(
    year: int, *, include_testing: bool = ..., backend: Literal["fastf1", "f1timing", "ergast"] | None = ...
) -> pd.DataFrame: ...
