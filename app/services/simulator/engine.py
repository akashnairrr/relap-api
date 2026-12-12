"""The what-if engine (v1: one driver's tyre strategy, everyone else replays reality).

The edited driver's lap times are their real lap times plus the model's view of
what the change is worth on each lap:

    sim_lap = real_lap + (tyre term on the new tyres - tyre term on the real tyres)
                       + (pit loss of the new plan - pit loss of the real plan)

so with no change the result is exactly the real race, and real-world effects
the model doesn't know about (lap 1, traffic, mistakes) stay in. Where a real
pit lap becomes a normal lap, the model's clean lap time is used instead.

On top of that the engine applies traffic for the edited driver only: a pass
the real race didn't have needs a pace advantage above the track's overtaking
threshold, no passing under SC/VSC, and the queue closes up behind a safety car.

In changing conditions a swap between kinds of tyre (slicks, intermediates,
full wets) is priced from the field: the gap between the two kinds on that lap,
measured from cars that ran each. Where the field didn't run both, the swap is
refused.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any

import numpy as np

from .fit import lap_times
from .model import (
    NEUTRAL_STATUSES,
    RED,
    SC,
    UNKNOWN_COMPOUNDS,
    DriverData,
    FitParams,
    RaceModel,
    compound_order,
    is_wet,
    tyre_kind,
)


def is_finisher(status: str) -> bool:
    s = (status or "").strip()
    return s in ("Finished", "Lapped") or s.startswith("+")


class StrategyError(ValueError):
    """The requested strategy breaks a rule; the message is shown to the user."""


@dataclass(frozen=True)
class Stint:
    compound: str
    start_lap: int
    end_lap: int


def real_stints(driver: DriverData) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for lap in sorted(driver.laps, key=lambda x: x.lap):
        if not out or out[-1]["stint"] != lap.stint:
            out.append(
                {
                    "stint": lap.stint,
                    "start_lap": lap.lap,
                    "end_lap": lap.lap,
                    "compounds": [],
                    "start_age": lap.tyre_age or 1,
                }
            )
        out[-1]["end_lap"] = lap.lap
        if lap.compound not in UNKNOWN_COMPOUNDS:
            out[-1]["compounds"].append(lap.compound)
    result = []
    for s in out:
        comps = s["compounds"]
        compound = max(set(comps), key=comps.count) if comps else "UNKNOWN"
        result.append(
            {
                "compound": compound,
                "start_lap": s["start_lap"],
                "end_lap": s["end_lap"],
                "start_age": int(s["start_age"]),
            }
        )
    return result


def validate_stints(model: RaceModel, code: str, stints: list[Stint]) -> list[Stint]:
    driver = model.race.driver(code)
    n = driver.laps_completed
    fitted = set(model.params.deg_per_lap)
    if n == 0:
        raise StrategyError(f"{driver.code} didn't complete a lap, so there's no race to change for them.")
    if not stints:
        raise StrategyError("Add at least one stint.")
    stints = sorted(stints, key=lambda s: s.start_lap)
    real = [Stint(s["compound"], s["start_lap"], s["end_lap"]) for s in real_stints(driver)]
    if stints == real:
        return stints
    if stints[0].start_lap != 1:
        raise StrategyError("The first stint has to start on lap 1.")
    if stints[-1].end_lap != n:
        raise StrategyError(f"The last stint has to end on lap {n}, the last lap {driver.code} completed.")
    for prev, cur in itertools.pairwise(stints):
        if cur.start_lap != prev.end_lap + 1:
            raise StrategyError("Stints have to follow on from each other with no gaps or overlaps.")
    for s in stints:
        if s.end_lap < s.start_lap:
            raise StrategyError("A stint can't end before it starts.")
        if s.compound not in fitted:
            avail = ", ".join(compound_order(list(fitted)))
            raise StrategyError(f"{s.compound} isn't available in this race. Pick one of: {avail}.")
    for s in stints[:-1]:
        if s.end_lap < 2 or s.end_lap > n - 1:
            raise StrategyError("Stops can't be on lap 1 or the last lap.")
    wet_used = any(is_wet(s.compound) for s in stints)
    if is_finisher(driver.status) and not wet_used and len({s.compound for s in stints}) < 2:
        raise StrategyError("Without wet-weather tyres, a race needs at least two different dry compounds.")
    return stints


KIND_WORDS = {"SLICK": "slicks", "INTERMEDIATE": "intermediates", "WET": "full wets"}


def _lap_ranges(laps: list[int]) -> str:
    spans: list[list[int]] = []
    for n in laps:
        if spans and n == spans[-1][1] + 1:
            spans[-1][1] = n
        else:
            spans.append([n, n])
    return ", ".join(f"{a}" if a == b else f"{a} to {b}" for a, b in spans)


def _no_field_data(p: FitParams, lap: int, real: str | None, new: str) -> str:
    msg = (
        f"Nobody ran {KIND_WORDS[tyre_kind(new)]} next to {KIND_WORDS[tyre_kind(real)]} on lap {lap}, "
        "so there's no data for how fast they'd have been."
    )
    laps = max((len(v) for v in p.level_by_lap.values()), default=0)
    both = [n for n in range(1, laps + 1) if p.level(n, real) is not None and p.level(n, new) is not None]
    if both:
        return f"{msg} The field ran both on laps {_lap_ranges(both)}."
    return f"{msg} The field never ran both on the same lap."


def _plan(stints: list[Stint], real: list[dict[str, Any]]) -> tuple[dict[int, str], dict[int, int], set[int], set[int]]:
    comp: dict[int, str] = {}
    age: dict[int, int] = {}
    pit_in: set[int] = set()
    pit_out: set[int] = set()
    for i, s in enumerate(stints):
        start_age = 1
        for r in real:
            if r["start_lap"] == s.start_lap and r["compound"] == s.compound:
                start_age = r["start_age"]
        for lap in range(s.start_lap, s.end_lap + 1):
            comp[lap] = s.compound
            age[lap] = start_age + (lap - s.start_lap)
        if i < len(stints) - 1:
            pit_in.add(s.end_lap)
        if i > 0:
            pit_out.add(s.start_lap)
    return comp, age, pit_in, pit_out


def _field_median(model: RaceModel) -> dict[int, float]:
    by_lap: dict[int, list[float]] = {}
    for d in model.race.drivers:
        lt = lap_times(d)
        for lap in d.laps:
            if not (lap.pit_in or lap.pit_out):
                by_lap.setdefault(lap.lap, []).append(lt[lap.lap])
    return {n: float(np.median(v)) for n, v in by_lap.items()}


def positions_by_lap(times: dict[str, dict[int, float]]) -> dict[str, dict[int, int]]:
    max_lap = max((max(t) for t in times.values() if t), default=0)
    pos: dict[str, dict[int, int]] = {c: {} for c in times}
    for lap in range(1, max_lap + 1):
        cars = sorted((t[lap], c) for c, t in times.items() if lap in t)
        for i, (_, c) in enumerate(cars):
            pos[c][lap] = i + 1
    return pos


def classify(times: dict[str, dict[int, float]]) -> dict[str, int]:
    rows = sorted(((-max(t), t[max(t)], c) for c, t in times.items() if t))
    return {c: i + 1 for i, (_, _, c) in enumerate(rows)}


def _neighbours(
    times: dict[str, dict[int, float]], lap: int, code: str
) -> tuple[tuple[float, str] | None, tuple[float, str] | None]:
    cars = sorted((t[lap], c) for c, t in times.items() if lap in t)
    idx = [c for _, c in cars].index(code)
    ahead = cars[idx - 1] if idx > 0 else None
    behind = cars[idx + 1] if idx + 1 < len(cars) else None
    return ahead, behind


def simulate(model: RaceModel, code: str, stints: list[Stint]) -> dict[str, Any]:
    race, p = model.race, model.params
    driver = race.driver(code)
    stints = validate_stints(model, code, stints)
    real = real_stints(driver)
    comp_n, age_n, pin_n, pout_n = _plan(stints, real)
    laps = driver.lap_map()
    last = laps[driver.laps_completed]
    if last.pit_in:  # retired into the pits: that lap happens whatever the plan (FastF1 may flag it an out-lap too)
        pin_n.add(last.lap)
        if last.pit_out:
            pout_n.add(last.lap)
    n_laps = driver.laps_completed
    lt_real = lap_times(driver)
    field = _field_median(model)

    real_times = {d.code: {lap.lap: lap.time for lap in d.laps} for d in race.drivers}
    pit_laps = {d.code: {lap.lap for lap in d.laps if lap.pit_in or lap.pit_out} for d in race.drivers}
    real_t = real_times[code]
    sim_times = {c: dict(t) for c, t in real_times.items()}
    sim_t: dict[int, float] = {0: 0.0}

    effect = {"tyres": 0.0, "pit_stops": 0.0, "traffic": 0.0, "safety_car": 0.0}
    held: dict[int, dict[str, Any]] = {}
    passes: list[dict[str, Any]] = []
    lap_rows: list[dict[str, Any]] = []

    for n in range(1, n_laps + 1):
        lap = laps[n]
        neutral = lap.status in NEUTRAL_STATUSES
        factor = p.sc_pit_factor if neutral else 1.0
        n_in, n_out = n in pin_n, n in pout_n
        pit_new = factor * ((p.pit_in_loss if n_in else 0.0) + (p.pit_out_loss if n_out else 0.0))
        pit_real = factor * ((p.pit_in_loss if lap.pit_in else 0.0) + (p.pit_out_loss if lap.pit_out else 0.0))
        same_pit = lap.pit_in == n_in and lap.pit_out == n_out
        # None: a swap between kinds of tyre on a lap where the field didn't run both
        gap = 0.0 if neutral else p.kind_gap(n, lap.compound, comp_n[n])
        tyre_d = 0.0
        if not neutral and gap is not None:
            tyre_d = p.tyre_term(comp_n[n], age_n[n]) - p.tyre_term(lap.compound, lap.tyre_age) + gap

        if same_pit or n == 1 or not (lap.pit_in or lap.pit_out):
            if gap is None:
                raise StrategyError(_no_field_data(p, n, lap.compound, comp_n[n]))
            cand = lt_real[n] + tyre_d + (pit_new - pit_real)
            pit_part = pit_new - pit_real
        elif neutral:
            cand = field.get(n, lt_real[n]) + pit_new
            pit_part = cand - lt_real[n]
        else:
            model_lap = p.lap_time(code, n, comp_n[n], age_n[n])
            if model_lap is None:
                if gap is None:
                    raise StrategyError(_no_field_data(p, n, lap.compound, comp_n[n]))
                model_lap = lt_real[n] - pit_real + tyre_d
            cand = model_lap + pit_new
            pit_part = pit_new - pit_real
        effect["tyres"] += (cand - lt_real[n]) - pit_part
        effect["pit_stops"] += pit_part

        t_cand = sim_t[n - 1] + cand
        t_new = t_cand
        pitting_self = n_in or n_out
        if n > 1 and not pitting_self:
            order = sorted((t[n - 1], c) for c, t in sim_times.items() if n - 1 in t and c != code)
            ahead = [c for t, c in order if t < sim_t[n - 1]]
            a = ahead[-1] if ahead else None
            nxt = laps.get(n + 1)
            sc_ends = lap.status in (SC, RED) and (nxt is None or nxt.status not in NEUTRAL_STATUSES)
            if a is not None and n in real_times[a] and n not in pit_laps[a]:
                t_a = real_times[a][n]
                lap_a = t_a - real_times[a][n - 1]
                new_pass = t_cand < t_a and not real_t[n] < t_a
                if neutral:
                    if new_pass:
                        t_new = t_a + p.min_follow_gap
                    if sc_ends:
                        t_new = min(t_new, max(t_a + p.sc_queue_gap, real_t[n]))
                    effect["safety_car"] += t_new - t_cand
                elif new_pass:
                    advantage = lap_a - cand
                    if advantage >= p.overtake_threshold:
                        passes.append({"lap": n, "driver": a})
                    else:
                        t_new = t_a + p.min_follow_gap
                        held[n] = {"driver": a, "loss": t_new - t_cand}
                        effect["traffic"] += t_new - t_cand
            elif a is None and sc_ends:
                # Leading at the end of a safety car: the queue behind closes up, so the lead shrinks
                # to one queue gap (never past the real race, so an unchanged run stays exact).
                behind = [t[n] for c, t in sim_times.items() if c != code and n in t and n not in pit_laps[c]]
                if behind:
                    t_new = max(t_new, min(min(behind) - p.sc_queue_gap, real_t[n]))
                    effect["safety_car"] += t_new - t_cand
        sim_t[n] = t_new
        sim_times[code][n] = t_new
        lap_rows.append(
            {
                "lap": n,
                "status": lap.status,
                "real_lap_time": lt_real[n],
                "sim_lap_time": t_new - sim_t[n - 1],
                "real_compound": lap.compound,
                "real_tyre_age": lap.tyre_age,
                "sim_compound": comp_n[n],
                "sim_tyre_age": age_n[n],
                "real_pit": "in" if lap.pit_in else ("out" if lap.pit_out else None),
                "sim_pit": "in" if n_in else ("out" if n_out else None),
                "held_by": held.get(n, {}).get("driver"),
            }
        )

    real_pos = positions_by_lap(real_times)
    sim_pos = positions_by_lap(sim_times)
    real_class = classify(real_times)
    sim_class = classify(sim_times)

    for row in lap_rows:
        n = row["lap"]
        row["sim_lap_time"] = round(float(row["sim_lap_time"]), 3)
        row["real_lap_time"] = round(float(row["real_lap_time"]), 3)
        row["diff"] = round(row["sim_lap_time"] - row["real_lap_time"], 3)
        row["real_position"] = real_pos[code].get(n)
        row["sim_position"] = sim_pos[code].get(n)
        row["gap_to_real"] = round(float(sim_t[n] - real_t[n]), 3)
        ra, rb = _neighbours(real_times, n, code)
        sa, sb = _neighbours(sim_times, n, code)
        row["real_gap_ahead"] = round(float(real_t[n] - ra[0]), 3) if ra else None
        row["real_gap_behind"] = round(float(rb[0] - real_t[n]), 3) if rb else None
        row["sim_gap_ahead"] = round(float(sim_t[n] - sa[0]), 3) if sa else None
        row["sim_gap_behind"] = round(float(sb[0] - sim_t[n]), 3) if sb else None
        row["sim_ahead"] = sa[1] if sa else None

    names = {d.code: d.name for d in race.drivers}
    classification: list[dict[str, Any]] = [
        {
            "code": d.code,
            "name": d.name,
            "team": d.team,
            "laps": d.laps_completed,
            "status": d.status,
            "official_position": d.finish_position,
            "real_position": real_class[d.code],
            "sim_position": sim_class[d.code],
        }
        for d in race.drivers
    ]
    classification.sort(key=lambda r: r["sim_position"])

    from .summary import build_summary  # local import keeps the module graph simple

    result = {
        "driver": code,
        "driver_name": names[code],
        "real_stints": real,
        "sim_stints": [s.__dict__ for s in stints],
        "unchanged": all(r["diff"] == 0 for r in lap_rows),
        "final": {
            "real_position": real_class[code],
            "sim_position": sim_class[code],
            "official_position": driver.finish_position,
            "time_delta": round(float(sim_t[n_laps] - real_t[n_laps]), 3),
            "laps": n_laps,
        },
        "effects": {k: round(float(v), 2) for k, v in effect.items()},
        "held": [{"lap": k, **v, "loss": round(float(v["loss"]), 2)} for k, v in sorted(held.items())],
        "passes": passes,
        "laps": lap_rows,
        "positions": {
            c: {
                "real": [real_pos[c].get(n) for n in range(1, race.total_laps + 1)],
                "sim": [sim_pos[c].get(n) for n in range(1, race.total_laps + 1)],
            }
            for c in real_times
        },
        "classification": classification,
    }
    result["summary"], result["confidence"] = build_summary(model, result)
    return result
