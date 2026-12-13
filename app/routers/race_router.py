from typing import Annotated

from fastapi import APIRouter, Query

from app.actions import race_actions
from app.errors import ERRORS
from app.lib.db import SessionDep
from app.lib.dependencies import ModelCacheDep
from app.lib.limits import SimulateRateLimit, SimulationGateDep
from app.models.race_crud_models import RaceDetailOut, RaceListOut, SimulateIn, SimulateOut

router = APIRouter(prefix="/api/races", tags=["races"], responses=ERRORS)


@router.get("")
async def races(session: SessionDep, season: Annotated[int, Query()]) -> RaceListOut:
    return await race_actions.list_races(session, season)


@router.get("/{season}/{rnd}")
async def race(session: SessionDep, cache: ModelCacheDep, season: int, rnd: int) -> RaceDetailOut:
    return await race_actions.get_race(session, cache, season, rnd)


@router.post("/{season}/{rnd}/simulate", dependencies=[SimulateRateLimit])
async def run_simulation(
    session: SessionDep, cache: ModelCacheDep, gate: SimulationGateDep, season: int, rnd: int, body: SimulateIn
) -> SimulateOut:
    return await race_actions.simulate_race(session, cache, gate, season, rnd, body)
