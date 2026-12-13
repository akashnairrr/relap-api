"""How far to trust a fitted race: checks run once at precompute time."""

from __future__ import annotations

from typing import Any

import numpy as np

from .engine import Stint, classify, positions_by_lap, real_stints, simulate
from .fit import DEFAULT_PIT_IN, DEFAULT_PIT_OUT, fit_race, lap_times, set_tyre_life
from .guess import guess_unknown_stints
from .model import NEUTRAL_STATUSES, UNKNOWN_COMPOUNDS, RaceData, RaceModel


def model_only_replay(model: RaceModel) -> dict[str, Any]:
    """Replay every driver from the model alone (real lap 1 and SC/VSC laps).

    No traffic and no per-lap noise, so this is a strict test of the tyre,
    fuel and pit numbers: how close does the model get on its own?
    """
    p = model.params
    real_times, model_times = {}, {}
    for d in model.race.drivers:
        lt = lap_times(d)
        t, out = 0.0, {}
        for lap in sorted(d.laps, key=lambda x: x.lap):
            model_lap = p.lap_time(d.code, lap.lap, lap.compound, lap.tyre_age)
            if lap.lap == 1 or lap.status in NEUTRAL_STATUSES or lap.compound in UNKNOWN_COMPOUNDS or model_lap is None:
                step = lt[lap.lap]
            else:
                step = model_lap
                step += p.pit_in_loss if lap.pit_in else 0.0
                step += p.pit_out_loss if lap.pit_out else 0.0
            t += step
            out[lap.lap] = t
        model_times[d.code] = out
        real_times[d.code] = {lap.lap: lap.time for lap in d.laps}
    rc, mc = classify(real_times), classify(model_times)
    diffs = [abs(rc[c] - mc[c]) for c in rc]
    rp, mp = positions_by_lap(real_times), positions_by_lap(model_times)
    lap_diffs = [abs(rp[c][n] - mp[c][n]) for c in rp for n in rp[c] if n in mp[c]]
    time_err = []
    for d in model.race.drivers:
        last = d.laps_completed
        if last:
            time_err.append(abs(model_times[d.code][last] - real_times[d.code][last]))
    return {
        "drivers": len(diffs),
        "exact": int(sum(1 for x in diffs if x == 0)),
        "within_one": int(sum(1 for x in diffs if x <= 1)),
        "within_one_share": float(np.mean([x <= 1 for x in diffs])) if diffs else 0.0,
        "mean_abs_finish_error": float(np.mean(diffs)) if diffs else 0.0,
        "mean_abs_position_error_all_laps": float(np.mean(lap_diffs)) if lap_diffs else 0.0,
        "median_abs_time_error_at_flag": float(np.median(time_err)) if time_err else 0.0,
    }


def baseline_check(model: RaceModel) -> dict[str, Any]:
    """Run the engine with every driver's real strategy: it must return the real race."""
    worst, mismatches = 0.0, 0
    for d in model.race.drivers:
        if d.laps_completed < 2:
            continue
        stints = [Stint(s["compound"], s["start_lap"], s["end_lap"]) for s in real_stints(d)]
        res = simulate(model, d.code, stints)
        worst = max(worst, *(abs(r["gap_to_real"]) for r in res["laps"]))
        mismatches += sum(1 for r in res["laps"] if r["real_position"] != r["sim_position"])
    return {"max_time_error": worst, "position_mismatches": mismatches}


# Places between a driver's official finish and where their lap times put them at the flag before their timing
# is called unreliable. Time penalties rarely move a driver this far.
TIMING_GAP = 5


def timing_doubts(quality: dict[str, Any]) -> dict[str, tuple[int, int]]:
    """Drivers whose lap times put them far from their official finish: code -> (official, on the road)."""
    out = {}
    for x in quality.get("data_check", {}).get("differences", []):
        if x["official"] and abs(x["official"] - x["on_the_road"]) >= TIMING_GAP:
            out[x["code"]] = (int(x["official"]), int(x["on_the_road"]))
    return out


def data_check(race: RaceData) -> dict[str, Any]:
    """Compare finishing order from lap times with the official classification."""
    times = {d.code: {lap.lap: lap.time for lap in d.laps} for d in race.drivers}
    computed = classify(times)
    differ = [
        {"code": d.code, "official": d.finish_position, "on_the_road": computed[d.code]}
        for d in race.drivers
        if d.finish_position and d.finish_position != computed[d.code]
    ]
    return {"differences": differ}


def build_model(race: RaceData) -> RaceModel:
    params = fit_race(race)
    guessed = guess_unknown_stints(race, params)
    if guessed:
        set_tyre_life(race, params)  # guessed stints count too, so no real lap is past a tyre's life
    model = RaceModel(race=race, params=params, quality={})
    model.quality = {
        "guessed_tyres": guessed,
        "model_only": model_only_replay(model),
        "data_check": data_check(race),
        "pit_loss_default": params.pit_in_loss == DEFAULT_PIT_IN and params.pit_out_loss == DEFAULT_PIT_OUT,
    }
    model.quality["baseline"] = baseline_check(model)
    return model
