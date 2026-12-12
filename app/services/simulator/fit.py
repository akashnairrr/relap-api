"""Fit the lap-time model for one race.

lap_time(d, l) = base(d) + fuel * l + offset(compound) + deg(compound) * tyre_age

Fitted by bounded least squares on clean green-flag laps (no lap 1, no pit
laps, no SC/VSC laps or the lap after them, FastF1 accuracy flag set), with
outliers trimmed. Tyre age resets at each stop and fuel doesn't, which is what
separates the two terms. Pit losses are measured against the fitted model.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.optimize import lsq_linear

from .model import DRY_EXCLUDED, GREEN, NEUTRAL_STATUSES, YELLOW, DriverData, FitParams, RaceData

FloatArray = npt.NDArray[np.float64]
# One clean lap: driver code, lap number, compound, tyre age, lap time
CleanRow = tuple[str, int, str, int, float]

DEFAULT_PIT_IN = 6.0
DEFAULT_PIT_OUT = 15.0
DEFAULT_SC_FACTOR = 0.5

# Pace advantage (seconds per lap) needed to pass on track. Rough values for
# circuits known to be hard to pass at; everything else uses the default.
OVERTAKE_THRESHOLDS = {
    "monaco": 3.0,
    "singapore": 1.6,
    "marina bay": 1.6,
    "hungar": 1.3,
    "zandvoort": 1.3,
    "imola": 1.3,
    "emilia": 1.3,
    "barcelona": 1.1,
    "spain": 1.1,
    "catalunya": 1.1,
    "suzuka": 1.0,
    "japan": 1.0,
}
DEFAULT_OVERTAKE_THRESHOLD = 0.8


def overtake_threshold_for(event_name: str, circuit: str) -> float:
    key = f"{event_name} {circuit}".lower()
    for needle, value in OVERTAKE_THRESHOLDS.items():
        if needle in key:
            return value
    return DEFAULT_OVERTAKE_THRESHOLD


def lap_times(driver: DriverData) -> dict[int, float]:
    """Lap times derived from end-of-lap race times, so they always add up."""
    out: dict[int, float] = {}
    prev = 0.0
    for lap in sorted(driver.laps, key=lambda x: x.lap):
        out[lap.lap] = lap.time - prev
        prev = lap.time
    return out


def _clean_rows(race: RaceData) -> list[CleanRow]:
    rows: list[CleanRow] = []
    for d in race.drivers:
        lt = lap_times(d)
        laps = d.lap_map()
        times = [v for v in lt.values() if v > 0]
        if not times:
            continue
        med = float(np.median(times))
        for n, lap in laps.items():
            prev = laps.get(n - 1)
            if n == 1 or lap.pit_in or lap.pit_out:
                continue
            if lap.status not in (GREEN, YELLOW) or not lap.accurate:
                continue
            if prev is not None and (prev.status in NEUTRAL_STATUSES or prev.pit_in):
                continue
            if lap.compound is None or lap.compound in DRY_EXCLUDED or lap.tyre_age is None:
                continue
            t = lt[n]
            if not (0 < t < med * 1.07):
                continue
            rows.append((d.code, n, lap.compound, lap.tyre_age, t))
    return rows


def _solve(rows: list[CleanRow], drivers: list[str], compounds: list[str], ref: str) -> tuple[FloatArray, list[str]]:
    off_cols = [c for c in compounds if c != ref]
    X, y = _design(rows, drivers, compounds, ref, off_cols)
    n_d, n_c = len(drivers), len(compounds)
    lo = np.concatenate([np.full(n_d, 0.0), [-0.3], np.full(len(off_cols), -5.0), np.zeros(n_c)])
    hi = np.concatenate([np.full(n_d, 400.0), [0.05], np.full(len(off_cols), 5.0), np.full(n_c, 1.0)])
    sol = lsq_linear(X, y, bounds=(lo, hi), lsmr_tol="auto")
    return np.asarray(sol.x, dtype=np.float64), off_cols


def fit_race(race: RaceData) -> FitParams:
    rows = _clean_rows(race)
    if len(rows) < 50:
        raise ValueError(f"Only {len(rows)} clean laps; not enough to fit this race")

    counts: dict[str, int] = {}
    for _, _, comp, _, _ in rows:
        counts[comp] = counts.get(comp, 0) + 1
    compounds = [c for c in race.dry_compounds() if counts.get(c, 0) >= 5]
    rows = [r for r in rows if r[2] in compounds]
    ref = "MEDIUM" if "MEDIUM" in compounds else max(compounds, key=lambda c: counts[c])
    drivers = sorted({r[0] for r in rows})

    keep = np.ones(len(rows), dtype=bool)
    rounds = 0
    while True:  # up to 3 rounds of fitting and trimming outliers
        rounds += 1
        sub = [r for r, k in zip(rows, keep, strict=True) if k]
        beta, off_cols = _solve(sub, drivers, compounds, ref)
        # Residuals on every row so trimmed rows can come back in.
        X_full, y_full = _design(rows, drivers, compounds, ref, off_cols)
        resid = y_full - X_full @ beta
        mad = float(np.median(np.abs(resid[keep] - np.median(resid[keep])))) or 0.1
        new_keep = np.abs(resid) <= max(3.5 * 1.4826 * mad, 0.5)
        if (new_keep == keep).all():
            break
        keep = new_keep
        if rounds == 3:
            break

    n_d = len(drivers)
    base = {code: float(beta[i]) for i, code in enumerate(drivers)}
    fuel = float(beta[n_d])
    offset = {ref: 0.0}
    for i, c in enumerate(off_cols):
        offset[c] = float(beta[n_d + 1 + i])
    deg = {c: float(beta[n_d + 1 + len(off_cols) + i]) for i, c in enumerate(compounds)}
    resid_kept = resid[keep]

    driver_compounds: dict[str, list[str]] = {}
    for d in race.drivers:
        driver_compounds[d.code] = sorted({lap.compound for lap in d.laps if lap.compound in compounds})

    params = FitParams(
        reference_compound=ref,
        base=base,
        fuel_per_lap=fuel,
        compound_offset=offset,
        deg_per_lap=deg,
        pit_in_loss=DEFAULT_PIT_IN,
        pit_out_loss=DEFAULT_PIT_OUT,
        sc_pit_factor=DEFAULT_SC_FACTOR,
        overtake_threshold=overtake_threshold_for(race.event_name, race.circuit),
        min_follow_gap=0.4,
        sc_queue_gap=0.9,
        n_clean_laps=int(keep.sum()),
        clean_mae=float(np.mean(np.abs(resid_kept))),
        clean_rmse=float(np.sqrt(np.mean(resid_kept**2))),
        driver_compounds=driver_compounds,
    )
    _fit_base_for_missing(race, params)
    _fit_pit_losses(race, params)
    return params


def _design(
    rows: list[CleanRow], drivers: list[str], compounds: list[str], ref: str, off_cols: list[str]
) -> tuple[FloatArray, FloatArray]:
    n_d, n_c = len(drivers), len(compounds)
    d_idx = {c: i for i, c in enumerate(drivers)}
    c_idx = {c: i for i, c in enumerate(compounds)}
    o_idx = {c: i for i, c in enumerate(off_cols)}
    X = np.zeros((len(rows), n_d + 1 + len(off_cols) + n_c))
    y = np.zeros(len(rows))
    for r, (code, lap, comp, age, t) in enumerate(rows):
        X[r, d_idx[code]] = 1.0
        X[r, n_d] = lap
        if comp in o_idx:
            X[r, n_d + 1 + o_idx[comp]] = 1.0
        X[r, n_d + 1 + len(off_cols) + c_idx[comp]] = age
        y[r] = t
    return X, y


def _fit_base_for_missing(race: RaceData, params: FitParams) -> None:
    """Drivers with no clean laps (early retirements) get the field's slowest pace."""
    if not params.base:
        return
    slowest = max(params.base.values())
    for d in race.drivers:
        params.base.setdefault(d.code, slowest)


def _field_median_by_lap(race: RaceData) -> dict[int, float]:
    by_lap: dict[int, list[float]] = {}
    for d in race.drivers:
        lt = lap_times(d)
        for lap in d.laps:
            if not (lap.pit_in or lap.pit_out):
                by_lap.setdefault(lap.lap, []).append(lt[lap.lap])
    return {n: float(np.median(v)) for n, v in by_lap.items() if v}


def _fit_pit_losses(race: RaceData, params: FitParams) -> None:
    """Pit loss = in-lap and out-lap time above what the model expects.

    The share paid under SC/VSC is measured against the field's median lap on
    the same laps, because the model doesn't cover neutralised laps.
    """
    ins: list[float] = []
    outs: list[float] = []
    fm_green: list[float] = []
    fm_neutral: list[float] = []
    field = _field_median_by_lap(race)
    for d in race.drivers:
        lt = lap_times(d)
        laps = d.lap_map()
        for n, lap in laps.items():
            if n == 1 or not lap.pit_in:
                continue
            out = laps.get(n + 1)
            if out is None or not out.pit_out:
                continue
            neutral = lap.status in NEUTRAL_STATUSES or out.status in NEUTRAL_STATUSES
            if not neutral:
                if lap.compound not in DRY_EXCLUDED:
                    ins.append(lt[n] - params.lap_time(d.code, n, lap.compound, lap.tyre_age))
                if out.compound not in DRY_EXCLUDED:
                    outs.append(lt[n + 1] - params.lap_time(d.code, n + 1, out.compound, out.tyre_age))
            if n in field and n + 1 in field:
                total = (lt[n] - field[n]) + (lt[n + 1] - field[n + 1])
                (fm_neutral if neutral else fm_green).append(total)

    ins = [x for x in ins if -2 < x < 60]
    outs = [x for x in outs if 0 < x < 60]
    if len(ins) >= 3:
        params.pit_in_loss = float(np.median(ins))
    if len(outs) >= 3:
        params.pit_out_loss = float(np.median(outs))
    fm_green = [x for x in fm_green if 5 < x < 80]
    fm_neutral = [x for x in fm_neutral if 0 < x < 80]
    if len(fm_green) >= 3 and len(fm_neutral) >= 2:
        factor = float(np.median(fm_neutral) / np.median(fm_green))
        params.sc_pit_factor = float(min(max(factor, 0.2), 0.9))
