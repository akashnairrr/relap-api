"""One function per use case. Routers call these; these call the store and the simulator."""

import asyncio
import datetime as dt

from sqlalchemy.ext.asyncio import AsyncSession

from app.errors import DomainError, ErrorCode
from app.lib.limits import SimulationGate
from app.models.race_crud_models import (
    DriverOut,
    ModelNumbersOut,
    RaceDetailOut,
    RaceListOut,
    RaceSummaryOut,
    SimulateIn,
    SimulateOut,
    StintOut,
)
from app.services import race_store
from app.services.race_store import ModelCache
from app.services.simulator import RaceModel, Stint, StrategyError, real_stints, simulate, timing_doubts
from app.services.simulator.model import compound_order

from .season_actions import DATA_NOTE, FIRST_SEASON


async def list_races(session: AsyncSession, season: int) -> RaceListOut:
    if season < FIRST_SEASON:
        return RaceListOut(season=season, races=[], note=DATA_NOTE)
    rows = await race_store.list_races(session, season, dt.datetime.now(dt.UTC).date())
    return RaceListOut(season=season, races=[RaceSummaryOut(**r) for r in rows], note=DATA_NOTE)


async def _load(session: AsyncSession, cache: ModelCache, season: int, rnd: int) -> RaceModel:
    model = await cache.get(session, season, rnd)
    if model is None and not await race_store.race_exists(session, season, rnd):
        raise DomainError(
            ErrorCode.RACE_NOT_FOUND, f"There's no round {rnd} in {season}.", {"season": season, "round": rnd}
        )
    if model is None:
        raise DomainError(
            ErrorCode.RACE_NOT_PROCESSED, "This race hasn't been processed yet.", {"season": season, "round": rnd}
        )
    return model


def _timing_note(official: int, road: int) -> str:
    return (
        f"Their lap times put them P{road} at the flag, but the official result is P{official}, "
        "so their timing data looks wrong. What-ifs for them may be off."
    )


async def get_race(session: AsyncSession, cache: ModelCache, season: int, rnd: int) -> RaceDetailOut:
    model = await _load(session, cache, season, rnd)
    r, p = model.race, model.params
    doubts = timing_doubts(model.quality)
    drivers = [
        DriverOut(
            code=d.code,
            name=d.name,
            team=d.team,
            grid=d.grid,
            official_position=d.finish_position,
            status=d.status,
            laps=d.laps_completed,
            real_stints=[StintOut(**s) for s in real_stints(d)],
            compounds_run=p.driver_compounds.get(d.code, []),
            can_change=d.laps_completed > 0,
            timing_note=_timing_note(*doubts[d.code]) if d.code in doubts else None,
        )
        for d in r.drivers
    ]
    drivers += [
        DriverOut(
            code=n.code,
            name=n.name,
            team=n.team,
            grid=None,
            official_position=None,
            status=n.status,
            laps=0,
            real_stints=[],
            compounds_run=[],
            can_change=False,
        )
        for n in r.non_starters
    ]
    drivers.sort(key=lambda x: (x.official_position is None, x.official_position or 99))
    return RaceDetailOut(
        season=r.season,
        round=r.round,
        event_name=r.event_name,
        circuit=r.circuit,
        total_laps=r.total_laps,
        compounds=compound_order(list(p.deg_per_lap)),
        estimated_compounds=p.estimated_compounds,
        drivers=drivers,
        model=ModelNumbersOut(
            pit_loss=round(p.pit_in_loss + p.pit_out_loss, 1),
            sc_pit_factor=round(p.sc_pit_factor, 2),
            overtake_threshold=p.overtake_threshold,
            deg_per_lap={c: round(v, 3) for c, v in p.deg_per_lap.items()},
            compound_offset={c: round(v, 3) for c, v in p.compound_offset.items()},
            clean_lap_error=round(p.clean_mae, 3),
            tyre_life=p.tyre_life,
        ),
        quality=model.quality,
    )


async def simulate_race(
    session: AsyncSession, cache: ModelCache, gate: SimulationGate, season: int, rnd: int, body: SimulateIn
) -> SimulateOut:
    model = await _load(session, cache, season, rnd)
    try:
        model.race.driver(body.driver)
    except KeyError:
        non_starter = next((n for n in model.race.non_starters if n.code == body.driver), None)
        if non_starter is not None:
            raise DomainError(
                ErrorCode.DRIVER_HAS_NO_LAPS,
                f"{non_starter.name} has no laps in this race, so there's no race to change for them.",
                {"driver": body.driver, "status": non_starter.status},
            ) from None
        raise DomainError(
            ErrorCode.DRIVER_NOT_IN_RACE, f"{body.driver} isn't in this race.", {"driver": body.driver}
        ) from None
    stints = [Stint(s.compound.upper(), s.start_lap, s.end_lap) for s in body.stints]
    try:
        # The engine is CPU work: run it off the event loop so other requests (and health checks) keep moving
        async with gate.slot():
            result = await asyncio.to_thread(simulate, model, body.driver, stints, rivals_react=body.rivals_react)
    except StrategyError as e:
        raise DomainError(ErrorCode.INVALID_STRATEGY, str(e)) from None
    return SimulateOut.model_validate(result)
