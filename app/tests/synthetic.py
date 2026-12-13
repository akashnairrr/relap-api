"""Made-up races with known numbers, for tests. Drivers and teams are fictional."""

from __future__ import annotations

from typing import TypedDict

import numpy as np

from app.services.simulator.model import GREEN, SC, DriverData, Lap, RaceData


class TrueParams(TypedDict):
    fuel_per_lap: float
    offset: dict[str, float]
    deg: dict[str, float]
    pit_in: float
    pit_out: float


TRUE_PARAMS: TrueParams = {
    "fuel_per_lap": -0.06,
    "offset": {"SOFT": -0.7, "MEDIUM": 0.0, "HARD": 0.45},
    "deg": {"SOFT": 0.11, "MEDIUM": 0.06, "HARD": 0.035},
    "pit_in": 5.0,
    "pit_out": 17.0,
}

NAMES = [
    ("ARL", "Ana Arlington", "Vector"),
    ("BEC", "Tomas Becker", "Vector"),
    ("CAS", "Luca Castell", "Orbit"),
    ("DUV", "Mia Duval", "Orbit"),
    ("EKS", "Jon Eksund", "Helix"),
    ("FAR", "Sami Farah", "Helix"),
    ("GOR", "Iris Gorman", "Pulse"),
    ("HAN", "Kenji Hanada", "Pulse"),
    ("IVE", "Nils Iversen", "Strata"),
    ("JAL", "Rosa Jalil", "Strata"),
    ("KOV", "Petr Kovac", "Delta Nine"),
    ("LIN", "Mei Lin", "Delta Nine"),
    ("MOR", "Diego Mora", "Kestrel"),
    ("NOV", "Eva Novak", "Kestrel"),
    ("OKA", "Ade Okafor", "Lumen"),
    ("PRI", "Ravi Prior", "Lumen"),
    ("QUI", "Lea Quinn", "Aster"),
    ("ROS", "Ben Rossi", "Aster"),
    ("SAN", "Ines Santos", "Corvid"),
    ("TAN", "Ola Tanaka", "Corvid"),
]

TOTAL_LAPS = 52
SC_LAPS = {30, 31, 32}


def _strategies(rng: np.random.Generator) -> list[list[tuple[str, int]]]:
    """Each strategy is a list of (compound, last lap of stint)."""
    plans = []
    for i in range(len(NAMES)):
        kind = i % 4
        if kind == 0:
            stop = int(rng.integers(15, 21))
            plans.append([("SOFT", stop), ("HARD", TOTAL_LAPS)])
        elif kind == 1:
            stop = int(rng.integers(22, 30))
            plans.append([("MEDIUM", stop), ("HARD", TOTAL_LAPS)])
        elif kind == 2:
            a = int(rng.integers(13, 17))
            b = int(rng.integers(33, 38))
            plans.append([("SOFT", a), ("MEDIUM", b), ("SOFT", TOTAL_LAPS)])
        else:
            plans.append([("MEDIUM", 30), ("HARD", TOTAL_LAPS)])  # stops under the SC
    return plans


def make_test_race(seed: int = 7, dirty_air: float = 0.0) -> RaceData:
    """A dry race with one safety car. dirty_air: seconds a car loses on a green lap it starts within 1 s of the car
    ahead, fading out by 2.5 s."""
    rng = np.random.default_rng(seed)
    tp = TRUE_PARAMS
    n = len(NAMES)
    base = 90.0 + 0.12 * np.arange(n) + rng.normal(0, 0.05, n)
    plans = _strategies(rng)
    dnf = {"KOV": 18}

    # Per-driver per-lap state.
    state = []
    for i in range(n):
        comp, age, pin, pout, stint = {}, {}, set(), set(), {}
        start = 1
        for s_idx, (c, end) in enumerate(plans[i]):
            for lap in range(start, end + 1):
                comp[lap] = c
                age[lap] = (2 if s_idx == 0 else 1) + lap - start
                stint[lap] = s_idx + 1
            if end < TOTAL_LAPS:
                pin.add(end)
                pout.add(end + 1)
            start = end + 1
        state.append((comp, age, pin, pout, stint))

    times: dict[int, dict[int, float]] = {i: {} for i in range(n)}
    held: dict[int, dict[int, int]] = {i: {} for i in range(n)}
    # Lap 1: staggered start.
    for i in range(n):
        times[i][1] = 100.0 + 0.3 * i + abs(rng.normal(0, 0.15))
    for lap in range(2, TOTAL_LAPS + 1):
        order = sorted((times[i][lap - 1], i) for i in range(n) if lap - 1 in times[i])
        prev_t: float | None = None
        prev_i: int | None = None
        for t_prev, i in order:
            code = NAMES[i][0]
            if code in dnf and lap > dnf[code]:
                continue
            comp, age, pin, pout, _ = state[i]
            if lap in SC_LAPS:
                step = 125.0 + rng.normal(0, 0.1)
                step += 0.5 * ((tp["pit_in"] if lap in pin else 0) + (tp["pit_out"] if lap in pout else 0))
            else:
                step = (
                    base[i]
                    + tp["fuel_per_lap"] * lap
                    + tp["offset"][comp[lap]]
                    + tp["deg"][comp[lap]] * age[lap]
                    + rng.normal(0, 0.2)
                )
                step += tp["pit_in"] if lap in pin else 0.0
                step += tp["pit_out"] if lap in pout else 0.0
                if lap - 1 in SC_LAPS:
                    step += 2.0  # restart lap
                elif prev_i is not None and lap not in pin and lap not in pout:
                    follow = t_prev - times[prev_i][lap - 1]
                    step += dirty_air * min(max((2.5 - follow) / 1.5, 0.0), 1.0)
            t = t_prev + step
            pitting = lap in pin or lap in pout
            if prev_t is not None and prev_i is not None and not pitting:
                if lap in SC_LAPS:
                    gap = 0.9
                    t = max(t, prev_t + 0.3)
                    if lap == max(SC_LAPS):
                        t = min(t, prev_t + gap)
                elif t < prev_t + 0.3:
                    ahead_step = prev_t - times[prev_i][lap - 1]
                    if ahead_step - step < 0.8:
                        t = prev_t + 0.4
                        held[i][lap] = prev_i
            times[i][lap] = t
            prev_t, prev_i = t, i

    leader_finish = min(times[i][TOTAL_LAPS] for i in range(n) if TOTAL_LAPS in times[i])
    drivers = []
    for i in range(n):
        code, name, team = NAMES[i]
        comp, age, pin, pout, stint = state[i]
        laps = []
        for lap in sorted(times[i]):
            laps.append(
                Lap(
                    lap=lap,
                    time=round(times[i][lap], 3),
                    compound=comp[lap],
                    tyre_age=age[lap],
                    stint=stint[lap],
                    pit_in=lap in pin,
                    pit_out=lap in pout,
                    status=SC if lap in SC_LAPS else GREEN,
                    accurate=True,
                )
            )
            if times[i][lap] >= leader_finish:
                break
        drivers.append(
            DriverData(code=code, name=name, team=team, grid=i + 1, finish_position=None, status="", laps=laps)
        )

    # Official-style classification.
    rows = sorted(drivers, key=lambda d: (-d.laps_completed, d.laps[-1].time))
    for pos, d in enumerate(rows, start=1):
        if d.code in dnf:
            d.status = "Gearbox"
            d.finish_position = pos
        else:
            behind = TOTAL_LAPS - d.laps_completed
            d.status = "Finished" if behind == 0 else f"+{behind} Lap{'s' if behind > 1 else ''}"
            d.finish_position = pos
    return RaceData(
        season=2021,
        round=1,
        event_name="Test Grand Prix",
        circuit="Test Circuit",
        total_laps=TOTAL_LAPS,
        drivers=drivers,
    )


MIXED_LAPS = 40
MIXED_TRUE = {
    "offset": {"INTERMEDIATE": 0.0, "SOFT": -0.6, "MEDIUM": 0.0},
    "deg": {"INTERMEDIATE": 0.08, "SOFT": 0.1, "MEDIUM": 0.05},
}


def mixed_wet_level(lap: int) -> float:
    return 100.0 + 0.15 * lap  # inters get slower as the track dries


def mixed_slick_level(lap: int) -> float:
    return 98.0 + 1.2 * max(0, 16 - lap)  # slicks are slow until the track is dry at lap 16


def make_mixed_race(seed: int = 3) -> RaceData:
    """A drying race: everyone starts on inters and switches to slicks between laps 10 and 19.

    Both kinds of tyre run side by side on clean laps 12 to 18.
    """
    rng = np.random.default_rng(seed)
    drivers = []
    for i, (code, name, team) in enumerate(NAMES):
        base = 0.12 * i + rng.normal(0, 0.05)
        stop = 10 + i // 2
        slick = "SOFT" if i % 2 else "MEDIUM"
        t = 0.0
        laps = []
        for lap in range(1, MIXED_LAPS + 1):
            on_slicks = lap > stop
            comp = slick if on_slicks else "INTERMEDIATE"
            age = lap - stop if on_slicks else lap
            level = mixed_slick_level(lap) if on_slicks else mixed_wet_level(lap)
            step = base + level + MIXED_TRUE["offset"][comp] + MIXED_TRUE["deg"][comp] * age + rng.normal(0, 0.2)
            step += 8.0 if lap == 1 else 0.0
            step += 5.0 if lap == stop else 0.0
            step += 17.0 if lap == stop + 1 else 0.0
            t += step
            laps.append(
                Lap(
                    lap=lap,
                    time=round(t, 3),
                    compound=comp,
                    tyre_age=age,
                    stint=2 if on_slicks else 1,
                    pit_in=lap == stop,
                    pit_out=lap == stop + 1,
                )
            )
        drivers.append(
            DriverData(code=code, name=name, team=team, grid=i + 1, finish_position=None, status="", laps=laps)
        )
    for pos, d in enumerate(sorted(drivers, key=lambda d: d.laps[-1].time), start=1):
        d.finish_position, d.status = pos, "Finished"
    return RaceData(
        season=2021,
        round=2,
        event_name="Drying Grand Prix",
        circuit="Test Circuit",
        total_laps=MIXED_LAPS,
        drivers=drivers,
    )


LATE_SC_LAPS = 58
LATE_SC = {53, 54, 55, 56, 57}  # the safety car comes out on lap 53; the race restarts for the last lap


def make_late_safety_car_race(seed: int = 11, bec_stops: bool = True) -> RaceData:
    """A late safety car and a one-lap shoot-out: the shape of a title decider.

    ARL leads on old hards by about 10 seconds. BEC pits under the safety car for new softs, the queue closes up
    behind ARL, and BEC passes ARL on the last lap. Nobody else stops under the safety car. With bec_stops False,
    BEC stays out too and nobody stops under the safety car.
    """
    rng = np.random.default_rng(seed)
    tp = TRUE_PARAMS
    names = NAMES[:12]
    n = len(names)
    base = [88.0, 88.2, *[88.7 + 0.1 * i for i in range(n - 2)]]
    plans: list[list[tuple[str, int]]] = []
    for i in range(n):
        if i == 0:
            plans.append([("MEDIUM", 14), ("HARD", LATE_SC_LAPS)])
        elif i == 1 and bec_stops:
            plans.append([("MEDIUM", 14), ("HARD", 53), ("SOFT", LATE_SC_LAPS)])
        elif i == 1:
            plans.append([("MEDIUM", 14), ("HARD", LATE_SC_LAPS)])
        else:
            plans.append([("MEDIUM", 15 + i), ("HARD", LATE_SC_LAPS)])

    state = []
    for plan in plans:
        comp, age, pin, pout, stint = {}, {}, set(), set(), {}
        start = 1
        for s_idx, (c, end) in enumerate(plan):
            for lap in range(start, end + 1):
                comp[lap], age[lap], stint[lap] = c, (2 if s_idx == 0 else 1) + lap - start, s_idx + 1
            if end < LATE_SC_LAPS:
                pin.add(end)
                pout.add(end + 1)
            start = end + 1
        state.append((comp, age, pin, pout, stint))

    times: dict[int, dict[int, float]] = {i: {1: 95.0 + 0.6 * i + abs(rng.normal(0, 0.1))} for i in range(n)}
    for lap in range(2, LATE_SC_LAPS + 1):
        order = sorted((times[i][lap - 1], i) for i in range(n))
        prev_t: float | None = None
        prev_i: int | None = None
        for t_prev, i in order:
            comp, age, pin, pout, _ = state[i]
            pit = (tp["pit_in"] if lap in pin else 0.0) + (tp["pit_out"] if lap in pout else 0.0)
            if lap in LATE_SC:
                # The leader follows the safety car and the cars behind catch up to the queue, 8 s a lap.
                # A car in the pits pays half its pit loss and rejoins wherever that puts it.
                if pit:
                    times[i][lap] = t_prev + 125.0 + 0.5 * pit + rng.normal(0, 0.05)
                    continue
                t = t_prev + (125.0 if prev_t is None else 117.0) + rng.normal(0, 0.05)
                if prev_t is not None:
                    t = max(t, prev_t + 0.9)
            else:
                step = (
                    base[i]
                    + tp["fuel_per_lap"] * lap
                    + tp["offset"][comp[lap]]
                    + tp["deg"][comp[lap]] * age[lap]
                    + rng.normal(0, 0.15)
                    + pit
                )
                if lap - 1 in LATE_SC:
                    step += 2.0  # restart lap
                t = t_prev + step
                if prev_t is not None and prev_i is not None and not pit and t < prev_t + 0.3:
                    ahead_step = prev_t - times[prev_i][lap - 1]
                    if ahead_step - step < 0.8:
                        t = prev_t + 0.4
            times[i][lap] = t
            if prev_t is None or t > prev_t:
                prev_t, prev_i = t, i

    drivers = []
    for i, (code, name, team) in enumerate(names):
        comp, age, pin, pout, stint = state[i]
        laps = [
            Lap(
                lap=lap,
                time=round(times[i][lap], 3),
                compound=comp[lap],
                tyre_age=age[lap],
                stint=stint[lap],
                pit_in=lap in pin,
                pit_out=lap in pout,
                status=SC if lap in LATE_SC else GREEN,
            )
            for lap in range(1, LATE_SC_LAPS + 1)
        ]
        drivers.append(
            DriverData(code=code, name=name, team=team, grid=i + 1, finish_position=None, status="Finished", laps=laps)
        )
    for pos, d in enumerate(sorted(drivers, key=lambda d: d.laps[-1].time), start=1):
        d.finish_position = pos
    return RaceData(
        season=2021,
        round=22,
        event_name="Test Grand Prix",
        circuit="Test Circuit",
        total_laps=LATE_SC_LAPS,
        drivers=drivers,
    )
