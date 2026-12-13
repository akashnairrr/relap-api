"""The what-if engine (one driver's tyre strategy; everyone else replays their real lap times, and a few may react).

The edited driver's lap times are their real lap times plus the model's view of
what the change is worth on each lap:

    sim_lap = real_lap + (tyre term on the new tyres - tyre term on the real tyres)
                       + (pit loss of the new plan - pit loss of the real plan)

so with no change the result is exactly the real race, and real-world effects
the model doesn't know about (lap 1, traffic, mistakes) stay in. Where a real
pit lap becomes a normal lap, the model's clean lap time is used instead.

Every car then races the cars ahead of it on the road, nearest first. A pass the
real race didn't have needs a pace advantage above the track's overtaking
threshold; a pass the real race had needs at least the pace advantage it had
then; a car that can't pass sits min_follow_gap behind, and keeps that loss.
Nobody makes a new pass under a VSC. A car that starts a lap closer behind
another than it really did pays the dirty-air cost for the difference, and one
now in clean air gains it back. Cars in or out of the pits don't hold anyone up.

A stop the real race didn't have, made under a safety car or VSC on the same
laps as rivals that really stopped then, drives the pit laps they drove (their
median), so cars that stop together keep their order and gap.

Under a safety car (or a red flag) the whole field queues, so nobody passes
anyone except through the pits. The queue's slots, each car's end-of-lap time,
stay as they were in the real race; a car whose race has changed takes the slot
of its place in the queue, and every car behind it moves down a slot. A rival
moved down keeps that loss after the restart, on top of its real lap times.

In changing conditions a swap between kinds of tyre (slicks, intermediates,
full wets) is priced from the field: the gap between the two kinds on that lap,
measured from cars that ran each. Where the field didn't run both, the swap is
refused.

Rivals react (on by default): when the edited driver makes a stop the real race
didn't have, up to MAX_REACTIONS cars near them on the road may change a stop to
answer it. Under a safety car or VSC a rival can stop on the same lap (moving its
next stop there, or adding one); on a green lap a car just ahead can cover the
undercut by pitting on the next lap. A rival takes the change only if it wins
back a place the edited driver's change took from it, and the whole race is run
again with it. Nearest rival first, so there's one result. Race control stays as
it was: the safety cars, VSCs and red flags come when they really did.
"""

from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np

from .fit import dirty_air_share, gaps_ahead, lap_times
from .model import (
    NEUTRAL_STATUSES,
    RED,
    SC,
    UNKNOWN_COMPOUNDS,
    DriverData,
    FitParams,
    Lap,
    RaceData,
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
                    "estimated": False,
                }
            )
        out[-1]["end_lap"] = lap.lap
        out[-1]["estimated"] = out[-1]["estimated"] or lap.estimated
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
                "estimated": bool(s["estimated"]),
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


# Laps where the field queues behind the safety car or stops for a red flag: nobody passes.
QUEUE_STATUSES = {SC, RED}
# Times closer than this are the same time (rounding in sums of lap times).
TOLERANCE = 1e-6


def real_pass(real_times: dict[str, dict[int, float]], c: str, a: str, lap: int) -> bool:
    """Did c pass a on this lap in the real race (behind at the end of the lap before, ahead at the end of this one)?"""
    rc, ra = real_times[c], real_times[a]
    if not (lap in rc and lap in ra and lap - 1 in rc and lap - 1 in ra):
        return False
    return rc[lap] < ra[lap] and ra[lap - 1] < rc[lap - 1]


def race_status(race: RaceData) -> dict[int, str]:
    """The track status of each lap, as most of the field saw it."""
    by_lap: dict[int, Counter[str]] = {}
    for d in race.drivers:
        for lap in d.laps:
            by_lap.setdefault(lap.lap, Counter())[lap.status] += 1
    return {n: c.most_common(1)[0][0] for n, c in by_lap.items()}


def requeue(
    lap: int,
    real_times: dict[str, dict[int, float]],
    sim_times: dict[str, dict[int, float]],
    pit_laps: dict[str, set[int]],
    edited: dict[str, bool],
    queue_gap: float,
) -> dict[str, float]:
    """Re-slot the safety-car queue on one lap; returns the new end-of-lap time of every car that moved.

    edited holds each car on a changed strategy and whether it pits on this lap. Cars pitting on this lap aren't
    in the queue. Each queuing car keeps its real slot unless the race has changed around it: a car whose time on
    the lap before differs from the real race (and an edited car whose real lap was a pit lap) goes back into the
    queue where it was on the lap before, since nobody passes under a safety car. Then each car takes the slot of
    its place. With no change, nothing moves.
    """

    def pitting(c: str) -> bool:
        return edited[c] if c in edited else lap in pit_laps[c]

    queue = [c for c, t in sim_times.items() if lap in t and lap - 1 in t and lap in real_times[c] and not pitting(c)]
    # An edited car whose real lap was a pit lap has no real queue slot: it gets one of its own below.
    slotless = [c for c in queue if c in edited and lap in pit_laps[c]]
    moved = [c for c in queue if abs(sim_times[c][lap - 1] - real_times[c][lap - 1]) > TOLERANCE]
    moved += [c for c in slotless if c not in moved]
    slots = sorted(real_times[c][lap] for c in queue if c not in slotless)
    if not moved or not slots:
        return {}
    order = sorted((c for c in queue if c not in moved), key=lambda c: real_times[c][lap])
    for c in sorted(moved, key=lambda c: sim_times[c][lap - 1]):
        t = sim_times[c][lap - 1]
        at = next((i for i, u in enumerate(order) if sim_times[u][lap - 1] > t), len(order))
        order.insert(at, c)
    for i, c in enumerate(order):
        if c not in slotless:
            continue
        if i == 0:
            extra = slots[0] - queue_gap
        elif i >= len(slots):
            extra = slots[-1] + queue_gap
        else:
            extra = (slots[i - 1] + slots[i]) / 2
        slots.insert(i, extra)
    return {c: s for c, s in zip(order, slots, strict=True) if abs(s - sim_times[c][lap]) > TOLERANCE}


def peer_pit_lap(race: RaceData, rivals: list[str], lap: int, kind: str) -> float | None:
    """The median real lap time, on this lap, of the rivals whose real stop had its in-lap (kind "in") or out-lap
    (kind "out") here, with the other half of the stop on the lap next to it; None when nobody stopped then."""
    times: list[float] = []
    for d in race.drivers:
        if d.code not in rivals:
            continue
        laps = d.lap_map()
        cur, prev, nxt = laps.get(lap), laps.get(lap - 1), laps.get(lap + 1)
        if cur is None or prev is None:
            continue
        in_lap = kind == "in" and cur.pit_in and nxt is not None and nxt.pit_out and not cur.pit_out
        out_lap = kind == "out" and cur.pit_out and prev.pit_in and not cur.pit_in
        if in_lap or out_lap:
            times.append(cur.time - prev.time)
    return float(np.median(times)) if times else None


@dataclass
class Plan:
    """One car's changed strategy, laid out lap by lap."""

    code: str
    stints: list[Stint]
    real: list[dict[str, Any]]
    comp: dict[int, str]
    age: dict[int, int]
    pit_in: set[int]
    pit_out: set[int]
    laps: dict[int, Lap]
    lt_real: dict[int, float]
    n_laps: int


def make_plan(model: RaceModel, code: str, stints: list[Stint]) -> Plan:
    driver = model.race.driver(code)
    stints = validate_stints(model, code, stints)
    real = real_stints(driver)
    comp, age, pin, pout = _plan(stints, real)
    laps = driver.lap_map()
    last = laps[driver.laps_completed]
    if last.pit_in:  # retired into the pits: that lap happens whatever the plan (FastF1 may flag it an out-lap too)
        pin.add(last.lap)
        if last.pit_out:
            pout.add(last.lap)
    return Plan(code, stints, real, comp, age, pin, pout, laps, lap_times(driver), driver.laps_completed)


@dataclass
class _Race:
    """What doesn't change between runs of one race."""

    model: RaceModel
    real_times: dict[str, dict[int, float]]
    pit_laps: dict[str, set[int]]
    lap_status: dict[str, dict[int, str]]
    status: dict[int, str]
    field: dict[int, float]
    last_lap: int


def _race_context(model: RaceModel) -> _Race:
    race = model.race
    return _Race(
        model=model,
        real_times={d.code: {lap.lap: lap.time for lap in d.laps} for d in race.drivers},
        pit_laps={d.code: {lap.lap for lap in d.laps if lap.pit_in or lap.pit_out} for d in race.drivers},
        lap_status={d.code: {lap.lap: lap.status for lap in d.laps} for d in race.drivers},
        status=race_status(race),
        field=_field_median(model),
        last_lap=max((d.laps_completed for d in race.drivers), default=0),
    )


def _plan_lap(ctx: _Race, plan: Plan, n: int) -> tuple[float, dict[str, float]]:
    """The planned lap time of an edited car on lap n, and how the change splits into tyres, stops and safety car."""
    p, race = ctx.model.params, ctx.model.race
    lap, lt_real, code = plan.laps[n], plan.lt_real, plan.code
    comp, age = plan.comp[n], plan.age[n]
    neutral = lap.status in NEUTRAL_STATUSES
    factor = p.sc_pit_factor if neutral else 1.0
    n_in, n_out = n in plan.pit_in, n in plan.pit_out
    pit_new = factor * ((p.pit_in_loss if n_in else 0.0) + (p.pit_out_loss if n_out else 0.0))
    pit_real = factor * ((p.pit_in_loss if lap.pit_in else 0.0) + (p.pit_out_loss if lap.pit_out else 0.0))
    pit_part = pit_new - pit_real
    same_pit = lap.pit_in == n_in and lap.pit_out == n_out
    # None: a swap between kinds of tyre on a lap where the field didn't run both
    gap = 0.0 if neutral else p.kind_gap(n, lap.compound, comp)
    tyre_d = 0.0
    if not neutral and gap is not None:
        tyre_d = p.tyre_term(comp, age) - p.tyre_term(lap.compound, lap.tyre_age) + gap

    # A new stop under a safety car or VSC: drive the pit laps the cars that really stopped on those laps drove,
    # so cars that stop together keep their order and gap. What that lap gains or loses beyond the stop's own
    # cost is the safety car's doing.
    peer = None
    if neutral and not same_pit and n > 1 and n_in != n_out:
        peer = peer_pit_lap(race, [c for c in ctx.real_times if c != code], n, "in" if n_in else "out")
    if peer is not None:
        return peer, {"tyres": 0.0, "pit_stops": pit_part, "safety_car": peer - lt_real[n] - pit_part}
    if same_pit or n == 1 or not (lap.pit_in or lap.pit_out):
        if gap is None:
            raise StrategyError(_no_field_data(p, n, lap.compound, comp))
        return lt_real[n] + tyre_d + pit_part, {"tyres": tyre_d, "pit_stops": pit_part, "safety_car": 0.0}
    if neutral:
        cand = ctx.field.get(n, lt_real[n]) + pit_new
        return cand, {"tyres": 0.0, "pit_stops": pit_part, "safety_car": cand - lt_real[n] - pit_part}
    model_lap = p.lap_time(code, n, comp, age)
    if model_lap is None:
        if gap is None:
            raise StrategyError(_no_field_data(p, n, lap.compound, comp))
        model_lap = lt_real[n] - pit_real + tyre_d
    cand = model_lap + pit_new
    return cand, {"tyres": cand - lt_real[n] - pit_part, "pit_stops": pit_part, "safety_car": 0.0}


@dataclass
class _Run:
    sim_times: dict[str, dict[int, float]]
    effect: dict[str, float]
    held: dict[int, dict[str, Any]]
    passes: list[dict[str, Any]]
    defended: list[dict[str, Any]]
    lap_rows: list[dict[str, Any]]


def _run(ctx: _Race, plans: dict[str, Plan], primary: str) -> _Run:
    """Race every lap: cars in plans drive their plan, the rest replay their real laps; everyone races everyone.
    The effects, holds, passes and lap rows are kept for the primary car only."""
    p = ctx.model.params
    real_times, pit_laps, lap_status = ctx.real_times, ctx.pit_laps, ctx.lap_status
    # Cars on their real strategy replay their real lap times; offset is how far the changed race (traffic, dirty
    # air, a safety-car queue) has moved them from their real time.
    others = [c for c in real_times if c not in plans]
    offset = dict.fromkeys(others, 0.0)
    sim_times: dict[str, dict[int, float]] = {c: {} for c in real_times}
    effect = {"tyres": 0.0, "pit_stops": 0.0, "traffic": 0.0, "safety_car": 0.0}
    held: dict[int, dict[str, Any]] = {}
    passes: list[dict[str, Any]] = []
    defended: list[dict[str, Any]] = []
    lap_rows: list[dict[str, Any]] = []

    def pits(c: str, n: int) -> bool:
        plan = plans.get(c)
        return n in plan.pit_in or n in plan.pit_out if plan else n in pit_laps[c]

    for n in range(1, ctx.last_lap + 1):
        # Each car's end-of-lap time before traffic: replayed real laps, or the plan's lap for an edited car.
        end = {c: real_times[c][n] + offset[c] for c in others if n in real_times[c]}
        queue_lap = n > 1 and ctx.status.get(n) in QUEUE_STATUSES
        row: dict[str, Any] | None = None
        for c, plan in plans.items():
            if n > plan.n_laps:
                continue
            cand, parts = _plan_lap(ctx, plan, n)
            end[c] = sim_times[c].get(n - 1, 0.0) + cand
            if c != primary:
                continue
            for k, v in parts.items():
                effect[k] += v
            lap = plan.laps[n]
            row = {
                "lap": n,
                "status": lap.status,
                "real_lap_time": plan.lt_real[n],
                "real_compound": lap.compound,
                "real_tyre_age": lap.tyre_age,
                "sim_compound": plan.comp[n],
                "sim_tyre_age": plan.age[n],
                # Seconds of this lap's tyre cost that come from running past the tyre's usual life
                "drop_off": 0.0 if lap.status in NEUTRAL_STATUSES else p.drop_off(plan.comp[n], plan.age[n]),
                "real_pit": "in" if lap.pit_in else ("out" if lap.pit_out else None),
                "sim_pit": "in" if n in plan.pit_in else ("out" if n in plan.pit_out else None),
            }

        # Green and VSC laps: every car races the cars ahead of it (under a safety car the queue is settled below).
        if n > 1 and not queue_lap:
            order = [c for _, c in sorted((sim_times[c][n - 1], c) for c in end if n - 1 in sim_times[c])]
            sim_gap = gaps_ahead(sim_times, n - 1)
            real_gap = gaps_ahead(real_times, n - 1)
            done: list[str] = []
            for c in order:
                t = end[c]
                neutral_c = lap_status[c].get(n) in NEUTRAL_STATUSES
                if not pits(c, n):
                    if not neutral_c:
                        # Dirty air: a car that sits closer behind another than it really did loses pace, and gains it
                        # back where it now runs in clean air.
                        loss = p.dirty_air * (dirty_air_share(sim_gap.get(c)) - dirty_air_share(real_gap.get(c)))
                        t += loss
                        if c == primary:
                            effect["traffic"] += loss
                    for a in reversed(done):  # nearest car ahead first
                        t_a = end[a]
                        if t >= t_a or pits(a, n):
                            continue
                        adv = (t_a - sim_times[a][n - 1]) - (t - sim_times[c][n - 1])
                        # A pass from the real race still happens if the pace for it is still there; a new one needs
                        # the track's overtaking threshold, and nobody makes a new pass under a VSC.
                        if real_pass(real_times, c, a, n):
                            real_adv = (real_times[a][n] - real_times[a][n - 1]) - (
                                real_times[c][n] - real_times[c][n - 1]
                            )
                            if adv >= real_adv - TOLERANCE:
                                continue
                        elif not neutral_c and adv >= p.overtake_threshold:
                            if c == primary:
                                passes.append({"lap": n, "driver": a})
                            continue
                        new_t = t_a + p.min_follow_gap
                        if c == primary:
                            effect["safety_car" if neutral_c else "traffic"] += new_t - t
                            if not neutral_c:
                                held[n] = {"driver": a, "loss": new_t - t}
                        elif a == primary and not neutral_c:
                            defended.append({"lap": n, "driver": c, "loss": new_t - t})
                        t = new_t
                end[c] = t
                done.append(c)

        for c, t in end.items():
            sim_times[c][n] = t
        if queue_lap:
            edited = {c: pits(c, n) for c in plans}
            for c, t in requeue(n, real_times, sim_times, pit_laps, edited, p.sc_queue_gap).items():
                if c == primary:
                    effect["safety_car"] += t - sim_times[c][n]
                sim_times[c][n] = t
        for c in others:
            if n in sim_times[c]:
                offset[c] = sim_times[c][n] - real_times[c][n]
        if row is not None:
            sim_lap = sim_times[primary][n] - sim_times[primary].get(n - 1, 0.0)
            lap_rows.append({**row, "sim_lap_time": sim_lap, "held_by": held.get(n, {}).get("driver")})
    return _Run(sim_times, effect, held, passes, defended, lap_rows)


# Rivals that react: at most this many cars change a stop to answer the edited driver's new stops. A rival reacts
# only to win back a place the change took from it: it finished ahead of the edited driver in the real race, now
# finishes behind, and the new stop puts it ahead again without costing it a place overall. Every other chance to
# gain was there in the real race too, so it isn't a reason to change now.
MAX_REACTIONS = 5


def _finish_time(times: dict[int, float]) -> float:
    return times[max(times)]


def _reaction_options(ctx: _Race, code: str, s: int, under_sc: bool) -> list[tuple[list[Stint], int | None]]:
    """The strategies a rival could switch to, to answer a stop on lap s: under a safety car or VSC, stop on lap s
    too (moving its next stop there, or adding one onto each dry compound if it had no stop left); on a green lap,
    cover it by bringing its next stop forward to lap s + 1. Each comes with the in-lap of the stop it moves."""
    driver = ctx.model.race.driver(code)
    n = driver.laps_completed
    stints = [Stint(r["compound"], r["start_lap"], r["end_lap"]) for r in real_stints(driver)]
    real_in = {st.end_lap for st in stints[:-1]}
    target = s if under_sc else s + 1
    if target < 2 or target > n - 1 or real_in & {s - 1, s, s + 1}:
        return []
    i = next(k for k, st in enumerate(stints) if st.start_lap <= target <= st.end_lap)
    if i < len(stints) - 1:
        cur, nxt = stints[i], stints[i + 1]
        moved = [*stints[:i], Stint(cur.compound, cur.start_lap, target), Stint(nxt.compound, target + 1, nxt.end_lap)]
        return [([*moved, *stints[i + 2 :]], cur.end_lap)]
    if not under_sc:
        return []
    cur = stints[i]
    dry = compound_order([c for c in ctx.model.params.deg_per_lap if tyre_kind(c) == "SLICK"])
    head = [*stints[:i], Stint(cur.compound, cur.start_lap, target)]
    return [([*head, Stint(c, target + 1, cur.end_lap)], None) for c in dry]


def _reactions(
    ctx: _Race, plans: dict[str, Plan], primary: str, run: _Run
) -> tuple[dict[str, Plan], _Run, list[dict[str, Any]]]:
    """Let up to MAX_REACTIONS rivals near the edited driver answer each of its new stops, one at a time, where that
    wins back the place the change took from them. Deterministic: one result, nearest rival first."""
    p = ctx.model.params
    main = plans[primary]
    real_in = {lap.lap for lap in main.laps.values() if lap.pit_in}
    window = p.pit_in_loss + p.pit_out_loss
    real_class = classify(ctx.real_times)
    reactions: list[dict[str, Any]] = []
    for s in sorted(main.pit_in - real_in):
        if s < 2 or s - 1 not in run.sim_times[primary]:
            continue
        under_sc = main.laps[s].status in NEUTRAL_STATUSES
        here = run.sim_times[primary][s - 1]
        near: list[tuple[float, str]] = []
        for c, t in run.sim_times.items():
            if c in plans or s - 1 not in t or s not in ctx.real_times[c]:
                continue
            g = t[s - 1] - here
            # Under a safety car any car close by can take the cheap stop; on a green lap the cars just ahead,
            # within a stop's time, cover the undercut.
            if (under_sc and abs(g) <= window) or (not under_sc and -window <= g < 0):
                near.append((abs(g), c))
        for _, c in sorted(near)[:MAX_REACTIONS]:
            if len(reactions) >= MAX_REACTIONS:
                break
            now = classify(run.sim_times)
            if real_class[c] > real_class[primary] or now[c] < now[primary]:
                continue  # it hasn't lost a place to the change
            before = now[c]
            best: tuple[tuple[int, float], dict[str, Plan], _Run, list[Stint], int | None] | None = None
            for option, moved_from in _reaction_options(ctx, c, s, under_sc):
                try:
                    trial = {**plans, c: make_plan(ctx.model, c, option)}
                except StrategyError:
                    continue
                trial_run = _run(ctx, trial, primary)
                after = classify(trial_run.sim_times)
                if after[c] > after[primary] or after[c] > before:
                    continue
                key = (after[c], _finish_time(trial_run.sim_times[c]))
                if best is None or key < best[0]:
                    best = (key, trial, trial_run, option, moved_from)
            if best is None:
                continue
            (pos, _), plans, run, stints, from_lap = best
            target = s if under_sc else s + 1
            new_stint = next(st for st in stints if st.start_lap == target + 1)
            reactions.append(
                {
                    "driver": c,
                    "lap": target,
                    "from_lap": from_lap,
                    "compound": new_stint.compound,
                    "reason": "safety_car" if under_sc else "cover",
                    "positions_gained": before - pos,
                }
            )
    return plans, run, reactions


def simulate(model: RaceModel, code: str, stints: list[Stint], rivals_react: bool = True) -> dict[str, Any]:
    race = model.race
    driver = race.driver(code)
    plan = make_plan(model, code, stints)
    ctx = _race_context(model)
    plans = {code: plan}
    run = _run(ctx, plans, code)
    reactions: list[dict[str, Any]] = []
    if rivals_react:
        plans, run, reactions = _reactions(ctx, plans, code, run)
    real_times, sim_times = ctx.real_times, run.sim_times
    real_t, sim_t = real_times[code], sim_times[code]
    n_laps = plan.n_laps
    lap_rows = run.lap_rows

    real_pos = positions_by_lap(real_times)
    sim_pos = positions_by_lap(sim_times)
    real_class = classify(real_times)
    sim_class = classify(sim_times)

    for row in lap_rows:
        n = row["lap"]
        row["sim_lap_time"] = round(float(row["sim_lap_time"]), 3)
        row["real_lap_time"] = round(float(row["real_lap_time"]), 3)
        row["diff"] = round(row["sim_lap_time"] - row["real_lap_time"], 3)
        row["drop_off"] = round(float(row["drop_off"]), 3)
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
        "real_stints": plan.real,
        "sim_stints": [s.__dict__ for s in plan.stints],
        "unchanged": all(r["diff"] == 0 for r in lap_rows),
        "rivals_react": rivals_react,
        "reactions": reactions,
        "final": {
            "real_position": real_class[code],
            "sim_position": sim_class[code],
            "official_position": driver.finish_position,
            "time_delta": round(float(sim_t[n_laps] - real_t[n_laps]), 3),
            "laps": n_laps,
        },
        "effects": {k: round(float(v), 2) for k, v in run.effect.items()},
        "held": [{"lap": k, **v, "loss": round(float(v["loss"]), 2)} for k, v in sorted(run.held.items())],
        "passes": run.passes,
        "defended": [{**d, "loss": round(float(d["loss"]), 2)} for d in run.defended],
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
