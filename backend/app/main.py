"""FastAPI app. It never calls FastF1: it loads a stored race model from
Postgres and runs the simulator on it."""
from __future__ import annotations

import datetime as dt
import os
from functools import lru_cache
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from strategysim import RaceModel, Stint, StrategyError, real_stints, simulate

from . import db

FIRST_SEASON = 2018
DATA_NOTE = ("Races before 2018 are left out: lap-by-lap tyre data only exists from the 2018 season on.")

app = FastAPI(title="Strategy what-if simulator", version=db.ENGINE_VERSION)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("CORS_ORIGINS", "http://localhost:3000").split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def show_demo() -> bool:
    return os.environ.get("SHOW_DEMO", "0") == "1"


class StintIn(BaseModel):
    compound: str
    start_lap: int = Field(ge=1)
    end_lap: int = Field(ge=1)


class SimulateIn(BaseModel):
    driver: str
    stints: list[StintIn] = Field(min_length=1, max_length=6)


@lru_cache(maxsize=32)
def _model(season: int, rnd: int, fitted_at: str) -> RaceModel:
    with db.connect() as conn:
        row = conn.execute("SELECT model FROM race_models WHERE season=%s AND round=%s",
                           (season, rnd)).fetchone()
    if row is None:
        raise KeyError((season, rnd))
    return RaceModel.from_dict(row["model"])


def load_model(season: int, rnd: int) -> RaceModel:
    with db.connect() as conn:
        row = conn.execute("SELECT fitted_at FROM race_models WHERE season=%s AND round=%s",
                           (season, rnd)).fetchone()
    if row is None:
        raise HTTPException(404, "This race hasn't been processed yet.")
    return _model(season, rnd, row["fitted_at"].isoformat())


@app.get("/api/health")
def health() -> dict[str, Any]:
    with db.connect() as conn:
        conn.execute("SELECT 1")
    return {"ok": True, "engine": db.ENGINE_VERSION}


@app.get("/api/seasons")
def seasons() -> dict[str, Any]:
    this_year = dt.date.today().year
    out = list(range(this_year, FIRST_SEASON - 1, -1))
    return {"seasons": out, "demo": show_demo(), "note": DATA_NOTE}


@app.get("/api/races")
def races(season: int) -> dict[str, Any]:
    if season < FIRST_SEASON and not (season == 0 and show_demo()):
        return {"season": season, "races": [], "note": DATA_NOTE}
    with db.connect() as conn:
        rows = conn.execute(
            """SELECT r.season, r.round, r.event_name, r.country, r.location, r.race_date, r.is_demo,
                      m.fitted_at IS NOT NULL AS available,
                      (m.quality -> 'model_only' ->> 'within_one')::int AS within_one,
                      (m.quality -> 'model_only' ->> 'drivers')::int AS drivers
               FROM races r LEFT JOIN race_models m USING (season, round)
               WHERE r.season = %s ORDER BY r.round""",
            (season,),
        ).fetchall()
    return {"season": season, "races": rows, "note": DATA_NOTE}


@app.get("/api/races/{season}/{rnd}")
def race(season: int, rnd: int) -> dict[str, Any]:
    model = load_model(season, rnd)
    r, p = model.race, model.params
    drivers = []
    for d in r.drivers:
        drivers.append({
            "code": d.code, "name": d.name, "team": d.team, "grid": d.grid,
            "official_position": d.finish_position, "status": d.status,
            "laps": d.laps_completed, "real_stints": real_stints(d),
            "compounds_run": p.driver_compounds.get(d.code, []),
        })
    drivers.sort(key=lambda x: (x["official_position"] is None, x["official_position"] or 99))
    return {
        "season": r.season, "round": r.round, "event_name": r.event_name, "circuit": r.circuit,
        "total_laps": r.total_laps, "is_demo": r.is_demo,
        "compounds": sorted(p.deg_per_lap, key=lambda c: p.compound_offset.get(c, 0.0)),
        "drivers": drivers,
        "model": {
            "pit_loss": round(p.pit_in_loss + p.pit_out_loss, 1),
            "sc_pit_factor": round(p.sc_pit_factor, 2),
            "overtake_threshold": p.overtake_threshold,
            "deg_per_lap": {c: round(v, 3) for c, v in p.deg_per_lap.items()},
            "compound_offset": {c: round(v, 3) for c, v in p.compound_offset.items()},
            "clean_lap_error": round(p.clean_mae, 3),
        },
        "quality": model.quality,
    }


@app.post("/api/races/{season}/{rnd}/simulate")
def run_simulation(season: int, rnd: int, body: SimulateIn) -> dict[str, Any]:
    model = load_model(season, rnd)
    try:
        model.race.driver(body.driver)
    except KeyError:
        raise HTTPException(404, f"{body.driver} didn't start this race.") from None
    stints = [Stint(s.compound.upper(), s.start_lap, s.end_lap) for s in body.stints]
    try:
        return simulate(model, body.driver, stints)
    except StrategyError as e:
        raise HTTPException(400, str(e)) from None
