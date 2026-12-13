"""Request and response schemas for the API."""

import datetime as dt
from typing import Any, Literal

from pydantic import BaseModel, Field


class SeasonsOut(BaseModel):
    seasons: list[int]
    # The latest season with a race ready to simulate: the one the race picker opens on
    default_season: int | None
    note: str


class RaceSummaryOut(BaseModel):
    season: int
    round: int
    event_name: str
    country: str | None
    location: str | None
    race_date: dt.date | None
    # ready: can be simulated; upcoming: not raced yet; failed: the data couldn't be loaded;
    # not_loaded: raced, but the data job hasn't run for it
    status: Literal["ready", "upcoming", "failed", "not_loaded"]
    within_one: int | None
    drivers: int | None


class RaceListOut(BaseModel):
    season: int
    races: list[RaceSummaryOut]
    note: str


class StintOut(BaseModel):
    compound: str
    start_lap: int
    end_lap: int
    start_age: int | None = None
    # The timing data had no compound for this stint, so it was guessed from its lap times
    estimated: bool = False


class DriverOut(BaseModel):
    code: str
    name: str
    team: str
    grid: int | None
    official_position: int | None
    status: str
    laps: int
    real_stints: list[StintOut]
    compounds_run: list[str]
    # False for a driver with no laps to change (didn't start, or no timing data); status says why
    can_change: bool = True
    # Set when the lap times put the driver far from their official finish, so their timing looks wrong
    timing_note: str | None = None


class ModelNumbersOut(BaseModel):
    pit_loss: float
    sc_pit_factor: float
    overtake_threshold: float
    deg_per_lap: dict[str, float]
    compound_offset: dict[str, float]
    clean_lap_error: float
    # Laps each dry compound usually lasts in this race; past that, every lap costs more than the one before
    tyre_life: dict[str, int]


class RaceDetailOut(BaseModel):
    season: int
    round: int
    event_name: str
    circuit: str
    total_laps: int
    compounds: list[str]
    # Compounds nobody ran in this race: their pace and wear are estimated
    estimated_compounds: list[str]
    drivers: list[DriverOut]
    model: ModelNumbersOut
    quality: dict[str, Any]


class StintIn(BaseModel):
    compound: str = Field(min_length=1, max_length=16)
    start_lap: int = Field(ge=1, le=200)
    end_lap: int = Field(ge=1, le=200)


class SimulateIn(BaseModel):
    driver: str = Field(min_length=1, max_length=8)
    stints: list[StintIn] = Field(min_length=1, max_length=6)
    # Up to 5 rivals near the driver may move a stop to answer a new one, when it gains them a place.
    rivals_react: bool = True


class HealthOut(BaseModel):
    ok: bool
    version: str
    engine: str


class FinalOut(BaseModel):
    real_position: int
    sim_position: int
    official_position: int | None
    time_delta: float
    laps: int


class EffectsOut(BaseModel):
    tyres: float
    pit_stops: float
    traffic: float
    safety_car: float


class HeldOut(BaseModel):
    """A car stuck behind another: in held, the car ahead of the edited driver; in defended, a rival stuck behind them."""

    lap: int
    driver: str
    loss: float


class ReactionOut(BaseModel):
    """A rival that moves a stop to answer the edited driver's new one."""

    driver: str
    lap: int  # the rival's new in-lap
    from_lap: int | None  # the in-lap of the real stop it moved; None for an extra stop
    compound: str  # the tyre it fits
    reason: Literal["safety_car", "cover"]
    positions_gained: int


class PassOut(BaseModel):
    lap: int
    driver: str


class LapRowOut(BaseModel):
    lap: int
    status: str
    real_lap_time: float
    sim_lap_time: float
    diff: float
    real_compound: str | None
    real_tyre_age: int | None
    sim_compound: str
    sim_tyre_age: int
    # Seconds of the lap's tyre cost from running past the tyre's usual life (0 within it)
    drop_off: float
    real_pit: Literal["in", "out"] | None
    sim_pit: Literal["in", "out"] | None
    held_by: str | None
    real_position: int | None
    sim_position: int | None
    gap_to_real: float
    real_gap_ahead: float | None
    real_gap_behind: float | None
    sim_gap_ahead: float | None
    sim_gap_behind: float | None
    sim_ahead: str | None


class PositionsOut(BaseModel):
    real: list[int | None]
    sim: list[int | None]


class ClassificationRowOut(BaseModel):
    code: str
    name: str
    team: str
    laps: int
    status: str
    official_position: int | None
    real_position: int
    sim_position: int


class ConfidenceOut(BaseModel):
    level: Literal["low", "medium", "high"]
    notes: list[str]


class SimulateOut(BaseModel):
    driver: str
    driver_name: str
    real_stints: list[StintOut]
    sim_stints: list[StintOut]
    unchanged: bool
    rivals_react: bool
    reactions: list[ReactionOut]
    final: FinalOut
    effects: EffectsOut
    held: list[HeldOut]
    passes: list[PassOut]
    defended: list[HeldOut]
    laps: list[LapRowOut]
    positions: dict[str, PositionsOut]
    classification: list[ClassificationRowOut]
    summary: str
    confidence: ConfidenceOut
