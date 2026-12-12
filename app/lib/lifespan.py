"""Startup and shutdown: check the database, keep the engine on app.state, refit stale races, close on exit."""

import asyncio
import contextlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from loguru import logger
from sqlalchemy import text

from app.config import get_settings
from app.services.refit import refit_stale

from .db import make_engine, make_sessionmaker


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    engine = make_engine(settings)
    async with engine.connect() as conn:  # fail fast if Postgres is unreachable
        await conn.execute(text("SELECT 1"))
    app.state.engine = engine
    app.state.sessionmaker = make_sessionmaker(engine)
    logger.info("Started in {} mode", settings.ENVIRONMENT.value)
    refit = asyncio.create_task(refit_stale(app.state.sessionmaker)) if settings.REFIT_ON_START else None
    try:
        yield
    finally:
        if refit is not None:
            refit.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await refit
        await engine.dispose()
