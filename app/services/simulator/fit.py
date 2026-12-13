"""Fit the lap-time model for one race.

lap_time(d, l) = base(d) + fuel * l + offset(compound) + deg(compound) * tyre_age + dirty_air * following(d, l)

Fitted by bounded least squares on clean green-flag laps (no lap 1, no pit
laps, no SC/VSC laps or the lap after them, FastF1 accuracy flag set), with
outliers trimmed. Tyre age resets at each stop and fuel doesn't, which is what
separates the two terms. Pit losses are measured against the fitted model.

When wet-weather tyres were run, the track changes too fast for one fuel term,
so each lap gets its own level per kind of tyre (slicks, intermediates, full
wets), measured from the cars that ran it:

lap_time(d, l) = base(d) + level(l, kind) + offset(compound) + deg(compound) * tyre_age + dirty_air * following(d, l)

following(d, l) is 1 for a lap started within 1 s of the car ahead, fading to 0 by
2.5 s (dirty_air_share). The model's own lap times (lap_time) are clean-air laps.

A compound nobody ran gets its offset and wear estimated from the compounds
either side of it, so every compound of the race can be picked.

Teams pit before a tyre falls away, so the laps above never show the drop-off.
Each dry compound gets a usual life for the race instead (set_tyre_life): the
oldest any car ran it, or a share of the race's medium life, whichever is longer.
Past that life the model adds a drop-off (FitParams.drop_off). Because life is
never shorter than what was run, every real lap has none, and the fit and the
unchanged race stay exactly as they were.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.optimize import lsq_linear

from .model import (
    DEFAULT_CLIFF,
    DRY_ORDER,
    DRY_SET_FROM_2019,
    GREEN,
    NEUTRAL_STATUSES,
    UNKNOWN_COMPOUNDS,
    YELLOW,
    DriverData,
    FitParams,
    Lap,
    RaceData,
    is_wet,
    tyre_kind,
)

FloatArray = npt.NDArray[np.float64]
# One clean lap: driver code, lap number, compound, tyre age, lap time
# driver, lap, compound, tyre age, lap time, share of the dirty-air cost (see dirty_air_share)
CleanRow = tuple[str, int, str, int, float, float]
# Column index of each (lap, tyre kind) level, in races where wet-weather tyres were run
Levels = dict[tuple[int, str], int]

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

# Dirty air: a car this close behind another at the start of a lap pays the full cost; by CLEAN_AIR_GAP it pays none.
DIRTY_AIR_GAP = 1.0
CLEAN_AIR_GAP = 2.5
DEFAULT_DIRTY_AIR = 0.2  # seconds per lap, when the race has too few laps either side to measure it
MAX_DIRTY_AIR = 0.5
MIN_DIRTY_AIR_LAPS = 20


# A compound's usual life as a share of the medium's, for compounds run only in short stints and compounds nobody
# ran. Starting values, to be tuned across stored races.
LIFE_RATIO = {
    "HYPERSOFT": 0.45,
    "ULTRASOFT": 0.5,
    "SUPERSOFT": 0.55,
    "SOFT": 0.6,
    "MEDIUM": 1.0,
    "HARD": 1.4,
    "SUPERHARD": 1.6,
}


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


def gaps_ahead(times: dict[str, dict[int, float]], lap: int) -> dict[str, float]:
    """Each car's gap to the car directly ahead on the road at the end of a lap (the leader has none)."""
    cars = sorted((t[lap], c) for c, t in times.items() if lap in t)
    return {c: t - cars[i - 1][0] for i, (t, c) in enumerate(cars) if i > 0}


def dirty_air_share(gap: float | None) -> float:
    """How much of the dirty-air cost a car pays at this gap to the car ahead: 1 close behind, 0 in clean air."""
    if gap is None or gap >= CLEAN_AIR_GAP:
        return 0.0
    if gap <= DIRTY_AIR_GAP:
        return 1.0
    return (CLEAN_AIR_GAP - gap) / (CLEAN_AIR_GAP - DIRTY_AIR_GAP)


def is_clean(lap: Lap, prev: Lap | None) -> bool:
    """A racing lap worth fitting to: not lap 1, not a pit lap, green or yellow, and not just after a neutralisation."""
    if lap.lap == 1 or lap.pit_in or lap.pit_out:
        return False
    if lap.status not in (GREEN, YELLOW) or not lap.accurate:
        return False
    return prev is None or (prev.status not in NEUTRAL_STATUSES and not prev.pit_in)


def _clean_rows(race: RaceData) -> list[CleanRow]:
    rows: list[CleanRow] = []
    times = {d.code: {lap.lap: lap.time for lap in d.laps} for d in race.drivers}
    last = max((d.laps_completed for d in race.drivers), default=0)
    gaps = {n: gaps_ahead(times, n) for n in range(1, last + 1)}
    for d in race.drivers:
        lt = lap_times(d)
        laps = d.lap_map()
        for n, lap in laps.items():
            if not is_clean(lap, laps.get(n - 1)):
                continue
            # Guessed compounds stay out of the fit, so a refit guesses them again from the real data alone.
            if lap.compound is None or lap.compound in UNKNOWN_COMPOUNDS or lap.tyre_age is None or lap.estimated:
                continue
            if lt[n] > 0:
                share = dirty_air_share(gaps.get(n - 1, {}).get(d.code))
                rows.append((d.code, n, lap.compound, lap.tyre_age, lt[n], share))
    if sum(1 for r in rows if is_wet(r[2])) >= 5:
        # Changing conditions: compare a lap with the field on the same kind of tyre that lap.
        groups: dict[tuple[int, str], list[float]] = {}
        for r in rows:
            groups.setdefault((r[1], tyre_kind(r[2])), []).append(r[4])
        med = {k: float(np.median(v)) for k, v in groups.items()}
        return [r for r in rows if r[4] < med[(r[1], tyre_kind(r[2]))] * 1.07]
    by_driver: dict[str, list[float]] = {}
    for d in race.drivers:
        by_driver[d.code] = [v for v in lap_times(d).values() if v > 0]
    return [r for r in rows if r[4] < float(np.median(by_driver[r[0]])) * 1.07]


def _solve(
    rows: list[CleanRow], drivers: list[str], compounds: list[str], off_cols: list[str], levels: Levels | None
) -> FloatArray:
    X, y = _design(rows, drivers, compounds, off_cols, levels)
    n_d, n_c = len(drivers), len(compounds)
    off_lim = np.full(len(off_cols), 5.0)
    if levels is None:
        lo_head = np.concatenate([np.full(n_d, 0.0), [-0.3]])
        hi_head = np.concatenate([np.full(n_d, 400.0), [0.05]])
    else:
        lo_head = np.full(n_d + len(levels), -np.inf)
        hi_head = np.full(n_d + len(levels), np.inf)
        # On a drying track, wear on tyres everyone fitted together looks just like the track changing.
        # A light pull towards no wear picks one answer; where the data can tell them apart, it wins.
        ridge = np.zeros((n_c, X.shape[1]))
        ridge[np.arange(n_c), X.shape[1] - 1 - n_c + np.arange(n_c)] = 1.0
        X, y = np.vstack([X, ridge]), np.concatenate([y, np.zeros(n_c)])
    lo = np.concatenate([lo_head, -off_lim, np.zeros(n_c), [0.0]])
    hi = np.concatenate([hi_head, off_lim, np.full(n_c, 1.0), [MAX_DIRTY_AIR]])
    sol = lsq_linear(X, y, bounds=(lo, hi), lsmr_tol="auto")
    return np.asarray(sol.x, dtype=np.float64)


def fit_race(race: RaceData) -> FitParams:
    rows = _clean_rows(race)
    if len(rows) < 50:
        raise ValueError(f"Only {len(rows)} clean laps; not enough to fit this race")

    counts: dict[str, int] = {}
    for r in rows:
        counts[r[2]] = counts.get(r[2], 0) + 1
    compounds = [c for c in race.compounds() if counts.get(c, 0) >= 5]
    rows = [r for r in rows if r[2] in compounds]
    levels: Levels | None = None
    if any(is_wet(c) for c in compounds):
        # A lap's level needs at least two cars on that kind of tyre.
        per: dict[tuple[int, str], int] = {}
        for r in rows:
            per[(r[1], tyre_kind(r[2]))] = per.get((r[1], tyre_kind(r[2])), 0) + 1
        levels = {k: i for i, k in enumerate(sorted(k for k, v in per.items() if v >= 2))}
        rows = [r for r in rows if (r[1], tyre_kind(r[2])) in levels]
        compounds = [c for c in compounds if any(r[2] == c for r in rows)]
    # One reference compound per kind of tyre; the levels carry the gap between kinds.
    kinds: dict[str, list[str]] = {}
    for c in compounds:
        kinds.setdefault(tyre_kind(c) if levels is not None else "SLICK", []).append(c)
    refs = ["MEDIUM" if "MEDIUM" in group else max(group, key=lambda c: counts[c]) for group in kinds.values()]
    off_cols = [c for c in compounds if c not in refs]
    drivers = sorted({r[0] for r in rows})
    # Dirty air is fitted with everything else, so pace lost following another car doesn't end up in a driver's base or
    # the fuel term. Where too few laps were run close behind and in clean air to tell, a typical value is used.
    close = sum(1 for r in rows if r[5] == 1.0)
    clear = sum(1 for r in rows if r[5] == 0.0)
    measure_dirty_air = close >= MIN_DIRTY_AIR_LAPS and clear >= MIN_DIRTY_AIR_LAPS
    if not measure_dirty_air:
        rows = [(*r[:5], 0.0) for r in rows]

    keep = np.ones(len(rows), dtype=bool)
    rounds = 0
    while True:  # up to 3 rounds of fitting and trimming outliers
        rounds += 1
        sub = [r for r, k in zip(rows, keep, strict=True) if k]
        beta = _solve(sub, drivers, compounds, off_cols, levels)
        # Residuals on every row so trimmed rows can come back in.
        X_full, y_full = _design(rows, drivers, compounds, off_cols, levels)
        resid = y_full - X_full @ beta
        mad = float(np.median(np.abs(resid[keep] - np.median(resid[keep])))) or 0.1
        new_keep = np.abs(resid) <= max(3.5 * 1.4826 * mad, 0.5)
        if (new_keep == keep).all():
            break
        keep = new_keep
        if rounds == 3:
            break

    n_d = len(drivers)
    n_mid = 1 if levels is None else len(levels)
    base = {code: float(beta[i]) for i, code in enumerate(drivers)}
    fuel = float(beta[n_d]) if levels is None else 0.0
    offset = dict.fromkeys(refs, 0.0)
    for i, c in enumerate(off_cols):
        offset[c] = float(beta[n_d + n_mid + i])
    deg = {c: float(beta[n_d + n_mid + len(off_cols) + i]) for i, c in enumerate(compounds)}
    dirty_air = float(beta[-1]) if measure_dirty_air else DEFAULT_DIRTY_AIR
    resid_kept = resid[keep]
    level_by_lap: dict[str, list[float | None]] = {}
    for (lap, kind), i in (levels or {}).items():
        if 0 < lap <= race.total_laps:
            level_by_lap.setdefault(kind, [None] * race.total_laps)[lap - 1] = float(beta[n_d + i])

    driver_compounds: dict[str, list[str]] = {}
    for d in race.drivers:
        driver_compounds[d.code] = sorted({lap.compound for lap in d.laps if lap.compound in compounds})

    params = FitParams(
        reference_compound=refs[0],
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
        level_by_lap=level_by_lap,
        dirty_air=dirty_air,
    )
    estimate_missing_compounds(race.season, params)
    set_tyre_life(race, params)
    _fit_base_for_missing(race, params)
    _fit_pit_losses(race, params)
    return params


def _design(
    rows: list[CleanRow], drivers: list[str], compounds: list[str], off_cols: list[str], levels: Levels | None
) -> tuple[FloatArray, FloatArray]:
    n_d, n_c = len(drivers), len(compounds)
    n_mid = 1 if levels is None else len(levels)
    d_idx = {c: i for i, c in enumerate(drivers)}
    c_idx = {c: i for i, c in enumerate(compounds)}
    o_idx = {c: i for i, c in enumerate(off_cols)}
    X = np.zeros((len(rows), n_d + n_mid + len(off_cols) + n_c + 1))
    y = np.zeros(len(rows))
    for r, (code, lap, comp, age, t, share) in enumerate(rows):
        X[r, d_idx[code]] = 1.0
        if levels is None:
            X[r, n_d] = lap
        else:
            X[r, n_d + levels[(lap, tyre_kind(comp))]] = 1.0
        if comp in o_idx:
            X[r, n_d + n_mid + o_idx[comp]] = 1.0
        X[r, n_d + n_mid + len(off_cols) + c_idx[comp]] = age
        X[r, -1] = share
        y[r] = t
    return X, y


def offered_dry_compounds(season: int, fitted: list[str]) -> list[str]:
    """The race's dry compounds: soft, medium and hard from 2019; before that, the range that was run."""
    if season >= 2019:
        return DRY_SET_FROM_2019
    idx = [DRY_ORDER.index(c) for c in fitted if c in DRY_ORDER]
    return DRY_ORDER[min(idx) : max(idx) + 1] if idx else []


def estimate_missing_compounds(season: int, params: FitParams) -> None:
    """Give a dry compound nobody ran the offset and wear on the line through its two nearest neighbours."""
    fitted = [c for c in DRY_ORDER if c in params.deg_per_lap]
    if len(fitted) < 2:
        return
    for c in offered_dry_compounds(season, fitted):
        if c in params.deg_per_lap:
            continue
        i = DRY_ORDER.index(c)
        near = sorted(fitted, key=lambda f: (abs(DRY_ORDER.index(f) - i), DRY_ORDER.index(f)))[:2]
        a, b = sorted(near, key=DRY_ORDER.index)
        ia, ib = DRY_ORDER.index(a), DRY_ORDER.index(b)
        w = (i - ia) / (ib - ia)
        off_a, off_b = params.compound_offset.get(a, 0.0), params.compound_offset.get(b, 0.0)
        params.compound_offset[c] = off_a + w * (off_b - off_a)
        deg_a, deg_b = params.deg_per_lap[a], params.deg_per_lap[b]
        params.deg_per_lap[c] = min(max(deg_a + w * (deg_b - deg_a), 0.0), 1.0)
        params.estimated_compounds.append(c)


def set_tyre_life(race: RaceData, params: FitParams) -> None:
    """Each dry compound's usual life in this race, and the default drop-off past it.

    Life is the oldest any car ran that compound (so no real lap is past it), or its LIFE_RATIO share of the medium's
    life, whichever is longer. The medium's life is the longest the race's evidence supports: each compound's oldest
    lap divided by its ratio. A compound run only in short stints, or not at all, gets its life from that ratio.
    Wet-weather tyres get none: the changing track carries their pace.
    """
    oldest: dict[str, int] = {}
    for d in race.drivers:
        for lap in d.laps:
            if lap.compound in LIFE_RATIO and lap.compound in params.deg_per_lap and lap.tyre_age:
                oldest[lap.compound] = max(oldest.get(lap.compound, 0), lap.tyre_age)
    if not oldest:
        return
    medium = max(age / LIFE_RATIO[c] for c, age in oldest.items())
    params.tyre_life = {
        c: max(oldest.get(c, 0), round(LIFE_RATIO[c] * medium)) for c in params.deg_per_lap if c in LIFE_RATIO
    }
    params.cliff = dict.fromkeys(params.tyre_life, DEFAULT_CLIFF)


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
                m_in = params.lap_time(d.code, n, lap.compound, lap.tyre_age)
                m_out = params.lap_time(d.code, n + 1, out.compound, out.tyre_age)
                if lap.compound in params.deg_per_lap and m_in is not None:
                    ins.append(lt[n] - m_in)
                if out.compound in params.deg_per_lap and m_out is not None:
                    outs.append(lt[n + 1] - m_out)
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
