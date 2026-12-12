"""Refit stored races when the engine changes, from the race data already in Postgres: no FastF1, no network."""

import asyncio

from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.services import race_store
from app.services.simulator import RaceModel, build_model


async def refit_stale(sessionmaker: async_sessionmaker[AsyncSession]) -> int:
    """Refit every race fitted by an older engine. Returns how many were refitted.

    Each race commits on its own, so the API keeps serving the old model of a race until its new one is saved.
    A loader change needs the races reloaded from FastF1 instead: `precompute season` does that.
    """
    async with sessionmaker() as session:
        stale = await race_store.stale_models(session)
    if not stale:
        return 0
    logger.info("Refitting {} races fitted by an older engine", len(stale))
    done = 0
    for season, rnd in stale:
        async with sessionmaker() as session:
            stored = await race_store.stored_model(session, season, rnd)
            if stored is None:
                continue
            data, fastf1_version = stored
            try:
                race = RaceModel.from_dict(data).race
                model = await asyncio.to_thread(build_model, race)
            except Exception:  # one bad race shouldn't stop the rest
                logger.exception("{} round {}: refit failed", season, rnd)
                continue
            await race_store.save_model(session, season, rnd, model, fastf1_version)
            await session.commit()
            done += 1
    logger.info("Refitted {} of {} races", done, len(stale))
    return done
