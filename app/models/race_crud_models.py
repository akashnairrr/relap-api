"""Request and response schemas for the API."""

import datetime as dt
from typing import Any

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
