"""Guess the tyre of a stint the timing data has no compound for, from its lap times.

Each compound the race was fitted on is tried, and the one whose modelled lap times sit
closest to the stint's real clean laps wins. Guessed laps are marked estimated: the fit
leaves them out, and the API shows them as estimated.
"""

from __future__ import annotations

import numpy as np

from .fit import is_clean, lap_times
from .model import UNKNOWN_COMPOUNDS, FitParams, Lap, RaceData

MIN_CLEAN_LAPS = 3


def guess_unknown_stints(race: RaceData, params: FitParams) -> list[dict[str, object]]:
    """Fill in stints with no compound. Returns what was guessed: driver, laps and compound."""
    candidates = [c for c in params.deg_per_lap if c not in params.estimated_compounds]
    guessed: list[dict[str, object]] = []
    for d in race.drivers:
        if d.code not in params.base:
            continue
        lt = lap_times(d)
        laps = d.lap_map()
        stints: dict[int, list[Lap]] = {}
        for lap in sorted(d.laps, key=lambda x: x.lap):
            stints.setdefault(lap.stint, []).append(lap)
        for stint in stints.values():
            if not all(lap.compound in UNKNOWN_COMPOUNDS or lap.estimated for lap in stint):
                continue
            clean = [lap for lap in stint if is_clean(lap, laps.get(lap.lap - 1)) and lt[lap.lap] > 0]
            best: tuple[float, str] | None = None
            for c in candidates:
                residuals = []
                for lap in clean:
                    model = params.lap_time(d.code, lap.lap, c, lap.tyre_age)
                    if model is not None:
                        residuals.append(lt[lap.lap] - model)
                if len(residuals) < MIN_CLEAN_LAPS:
                    continue
                score = float(np.median(np.abs(residuals)))
                if best is None or score < best[0]:
                    best = (score, c)
            if best is None:
                continue
            for lap in stint:
                lap.compound = best[1]
                lap.estimated = True
            guessed.append({"driver": d.code, "start_lap": stint[0].lap, "end_lap": stint[-1].lap, "compound": best[1]})
    return guessed
