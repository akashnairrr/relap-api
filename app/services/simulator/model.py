"""Data structures shared by the fit, the engine and the API.

Everything here is plain Python so the precompute job, notebooks, tests and the
API all use the same code. A RaceModel serialises to JSON and is what gets
stored in Postgres.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

# Lap status values. A neutralised lap is one where racing is suspended.
GREEN = "green"
YELLOW = "yellow"
SC = "sc"
VSC = "vsc"
RED = "red"
NEUTRAL_STATUSES = {SC, VSC, RED}

DRY_EXCLUDED = {"INTERMEDIATE", "WET", "UNKNOWN", "TEST_UNKNOWN", "", None}


@dataclass
class Lap:
    lap: int
    time: float  # seconds since race start at the end of this lap
    compound: str | None
    tyre_age: int | None  # laps on this set, counting this lap
    stint: int
    pit_in: bool = False  # driver entered the pits at the end of this lap
    pit_out: bool = False  # driver left the pits at the start of this lap
    status: str = GREEN
    accurate: bool = True
    position: int | None = None  # official running position, for data checks


@dataclass
class DriverData:
    code: str
    name: str
    team: str
    grid: int | None
    finish_position: int | None  # official classified position
    status: str  # official result status, e.g. "Finished", "+1 Lap", "Engine"
    laps: list[Lap]

    def lap_map(self) -> dict[int, Lap]:
        return {lap.lap: lap for lap in self.laps}

    @property
    def laps_completed(self) -> int:
        return max((lap.lap for lap in self.laps), default=0)


@dataclass
class RaceData:
    season: int
    round: int
    event_name: str
    circuit: str
    total_laps: int
    drivers: list[DriverData]
    is_demo: bool = False
    unknown_tyre_share: float = 0.0  # share of laps on wet or unknown tyres

    def driver(self, code: str) -> DriverData:
        for d in self.drivers:
            if d.code == code:
                return d
        raise KeyError(code)

    def dry_compounds(self) -> list[str]:
        seen: dict[str, int] = {}
        for d in self.drivers:
            for lap in d.laps:
                if lap.compound is not None and lap.compound not in DRY_EXCLUDED:
                    seen[lap.compound] = seen.get(lap.compound, 0) + 1
        order = ["HYPERSOFT", "ULTRASOFT", "SUPERSOFT", "SOFT", "MEDIUM", "HARD", "SUPERHARD"]
        return sorted(seen, key=lambda c: (order.index(c) if c in order else 99, c))


@dataclass
class FitParams:
    reference_compound: str
    base: dict[str, float]  # per-driver pace on the reference compound, new tyre, lap 0
    fuel_per_lap: float  # seconds gained per lap as fuel burns (negative)
    compound_offset: dict[str, float]  # pace offset versus the reference compound
    deg_per_lap: dict[str, float]  # seconds lost per lap of tyre age
    pit_in_loss: float
    pit_out_loss: float
    sc_pit_factor: float  # share of the normal pit loss paid under SC/VSC
    overtake_threshold: float  # pace advantage per lap needed to pass on track
    min_follow_gap: float  # closest a held-up car sits behind the car ahead
    sc_queue_gap: float  # gap per car in the queue behind a safety car
    n_clean_laps: int
    clean_mae: float
    clean_rmse: float
    driver_compounds: dict[str, list[str]] = field(default_factory=dict)

    def tyre_term(self, compound: str | None, age: int | None) -> float:
        if compound is None or compound not in self.deg_per_lap:
            return 0.0
        a = max(int(age or 1), 1)
        return self.compound_offset.get(compound, 0.0) + self.deg_per_lap[compound] * a

    def lap_time(self, code: str, lap: int, compound: str | None, age: int | None) -> float:
        return self.base[code] + self.fuel_per_lap * lap + self.tyre_term(compound, age)


@dataclass
class RaceModel:
    race: RaceData
    params: FitParams
    quality: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"race": asdict(self.race), "params": asdict(self.params), "quality": self.quality}

    @staticmethod
    def from_dict(data: dict[str, Any]) -> RaceModel:
        r = data["race"]
        drivers = [DriverData(**{**d, "laps": [Lap(**lap) for lap in d["laps"]]}) for d in r["drivers"]]
        race = RaceData(**{**r, "drivers": drivers})
        return RaceModel(race=race, params=FitParams(**data["params"]), quality=data["quality"])
