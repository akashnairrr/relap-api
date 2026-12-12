"""Startup and shutdown: check the database, keep the engine on app.state, close it on exit."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from loguru import logger
from sqlalchemy import text

from app.config import get_settings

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
    try:
        yield
    finally:
        await engine.dispose()
