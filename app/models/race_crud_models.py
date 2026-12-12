"""Request and response schemas for the API."""

import datetime as dt
from typing import Any, Literal

from pydantic import BaseModel, Field


class SeasonsOut(BaseModel):
    seasons: list[int]
    demo: bool
    note: str


class RaceSummaryOut(BaseModel):
    season: int
    round: int
    event_name: str
    country: str | None
    location: str | None
    race_date: dt.date | None
    is_demo: bool
    available: bool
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


class ModelNumbersOut(BaseModel):
    pit_loss: float
    sc_pit_factor: float
    overtake_threshold: float
    deg_per_lap: dict[str, float]
    compound_offset: dict[str, float]
    clean_lap_error: float


class RaceDetailOut(BaseModel):
    season: int
    round: int
    event_name: str
    circuit: str
    total_laps: int
    is_demo: bool
    compounds: list[str]
    drivers: list[DriverOut]
    model: ModelNumbersOut
    quality: dict[str, Any]


class StintIn(BaseModel):
    compound: str
    start_lap: int = Field(ge=1)
    end_lap: int = Field(ge=1)


class SimulateIn(BaseModel):
    driver: str
    stints: list[StintIn] = Field(min_length=1, max_length=6)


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
    lap: int
    driver: str
    loss: float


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
    final: FinalOut
    effects: EffectsOut
    held: list[HeldOut]
    passes: list[PassOut]
    laps: list[LapRowOut]
    positions: dict[str, PositionsOut]
    classification: list[ClassificationRowOut]
    summary: str
    confidence: ConfidenceOut
