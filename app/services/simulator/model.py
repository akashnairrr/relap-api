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

WET_COMPOUNDS = {"INTERMEDIATE", "WET"}
UNKNOWN_COMPOUNDS = {"UNKNOWN", "TEST_UNKNOWN", "", None}
# Softest to hardest, then the wet-weather tyres.
DRY_ORDER = ["HYPERSOFT", "ULTRASOFT", "SUPERSOFT", "SOFT", "MEDIUM", "HARD", "SUPERHARD"]
COMPOUND_ORDER = [*DRY_ORDER, "INTERMEDIATE", "WET"]
# From 2019 every race has the same three dry compounds, whether or not anyone ran them all.
DRY_SET_FROM_2019 = ["SOFT", "MEDIUM", "HARD"]

# Tyre drop-off: past a compound's usual life for the race, each lap costs cliff * (laps over life) ** 2 more,
# up to MAX_DROP_OFF a lap (past that a real car pits or the tyre fails).
DEFAULT_CLIFF = 0.02
MAX_DROP_OFF = 5.0


def is_wet(compound: str | None) -> bool:
    return compound in WET_COMPOUNDS


def tyre_kind(compound: str | None) -> str:
    """Slicks, intermediates or full wets. In changing conditions each kind has its own pace on each lap."""
    return compound if compound in WET_COMPOUNDS else "SLICK"


def compound_order(compounds: list[str]) -> list[str]:
    return sorted(compounds, key=lambda c: (COMPOUND_ORDER.index(c) if c in COMPOUND_ORDER else 99, c))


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
    estimated: bool = False  # the timing data had no compound for this stint, so it was guessed from lap times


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
class NonStarter:
    """A driver in the official result with no laps in the timing data, so there's no race to change for them."""

    code: str
    name: str
    team: str
    status: str  # official result status, e.g. "Did not start"; "No lap data" when the result gives none


# Bump when session_to_race changes what it builds, so `precompute season` reloads races built by an older loader.
LOADER_VERSION = 2


@dataclass
class RaceData:
    season: int
    round: int
    event_name: str
    circuit: str
    total_laps: int
    drivers: list[DriverData]
    unknown_tyre_share: float = 0.0  # share of laps with no tyre data
    non_starters: list[NonStarter] = field(default_factory=list)
    loader_version: int = 1  # races stored before the version was recorded count as 1

    def driver(self, code: str) -> DriverData:
        for d in self.drivers:
            if d.code == code:
                return d
        raise KeyError(code)

    def compounds(self) -> list[str]:
        """Every compound someone ran in this race, dry ones first."""
        seen = {lap.compound for d in self.drivers for lap in d.laps if lap.compound not in UNKNOWN_COMPOUNDS}
        return compound_order([c for c in seen if c is not None])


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
    # Compounds nobody ran: their offset and wear are estimated from the compounds either side.
    estimated_compounds: list[str] = field(default_factory=list)
    # Races where wet-weather tyres were run: the track's pace on each lap (index lap - 1) for each
    # kind of tyre (see tyre_kind), measured from the field. They replace the fuel term, and None
    # means nobody ran that kind of tyre on that lap.
    level_by_lap: dict[str, list[float | None]] = field(default_factory=dict)
    # Seconds a car loses on a lap it starts close behind another car (see fit.dirty_air_share).
    dirty_air: float = 0.0
    # Laps each dry compound usually lasts in this race, and how steeply it drops off past that (see drop_off).
    # Races fitted before the drop-off have neither, and wear on them stays a straight line.
    tyre_life: dict[str, int] = field(default_factory=dict)
    cliff: dict[str, float] = field(default_factory=dict)

    @property
    def changing_conditions(self) -> bool:
        return bool(self.level_by_lap)

    def drop_off(self, compound: str | None, age: int | None) -> float:
        """Extra seconds a lap costs once a tyre is past its usual life; zero up to it."""
        life = self.tyre_life.get(compound or "")
        if life is None:
            return 0.0
        over = max(int(age or 1), 1) - life
        if over <= 0:
            return 0.0
        return min(self.cliff.get(compound or "", DEFAULT_CLIFF) * over**2, MAX_DROP_OFF)

    def tyre_term(self, compound: str | None, age: int | None) -> float:
        if compound is None or compound not in self.deg_per_lap:
            return 0.0
        a = max(int(age or 1), 1)
        return self.compound_offset.get(compound, 0.0) + self.deg_per_lap[compound] * a + self.drop_off(compound, a)

    def level(self, lap: int, compound: str | None) -> float | None:
        levels = self.level_by_lap.get(tyre_kind(compound), [])
        return levels[lap - 1] if 0 < lap <= len(levels) else None

    def kind_gap(self, lap: int, real: str | None, new: str | None) -> float | None:
        """How much slower the new tyres' kind is than the real one's on this lap.

        Zero when both are the same kind; None when the field didn't run both kinds on that lap.
        """
        if real in UNKNOWN_COMPOUNDS or new in UNKNOWN_COMPOUNDS or tyre_kind(real) == tyre_kind(new):
            return 0.0
        a, b = self.level(lap, new), self.level(lap, real)
        return None if a is None or b is None else a - b

    def lap_time(self, code: str, lap: int, compound: str | None, age: int | None) -> float | None:
        """The model's clean lap time; None when nobody ran that kind of tyre on that lap."""
        if not self.changing_conditions:
            return self.base[code] + self.fuel_per_lap * lap + self.tyre_term(compound, age)
        level = self.level(lap, compound)
        return None if level is None else self.base[code] + level + self.tyre_term(compound, age)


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
        non_starters = [NonStarter(**n) for n in r.get("non_starters", [])]
        # Models stored before the demo race was dropped still carry is_demo.
        race = RaceData(
            **{**{k: v for k, v in r.items() if k != "is_demo"}, "drivers": drivers, "non_starters": non_starters}
        )
        return RaceModel(race=race, params=FitParams(**data["params"]), quality=data["quality"])
