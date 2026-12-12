"""Test setup: env vars are set before the app is imported, then the API runs against a real Postgres."""

import asyncio
import os
from collections.abc import AsyncIterator

os.environ["ENVIRONMENT"] = "test"
os.environ["SHOW_DEMO"] = "true"
os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://sim:sim@localhost:5432/relap_test")

import pytest
from alembic.config import Config
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text

from alembic import command
from app.config import ROOT, get_settings
from app.lib.db import make_engine, make_sessionmaker
from app.lib.lifespan import lifespan
from app.main import app
from app.services import race_store
from app.services.simulator import build_model
from app.services.simulator.synthetic import make_demo_race


@pytest.fixture(scope="session")
async def database() -> AsyncIterator[None]:
    """Fresh schema from the migrations, with the demo race loaded."""
    engine = make_engine(get_settings())
    async with engine.begin() as conn:
        await conn.execute(text("DROP SCHEMA public CASCADE"))
        await conn.execute(text("CREATE SCHEMA public"))
    await engine.dispose()
    # Alembic runs its own event loop, so run it in a thread
    await asyncio.to_thread(command.upgrade, Config(str(ROOT / "alembic.ini")), "head")

    engine = make_engine(get_settings())
    async with make_sessionmaker(engine)() as session:
        race = make_demo_race()
        await race_store.upsert_race(session, season=0, rnd=1, event_name=race.event_name, is_demo=True)
        await race_store.save_model(session, 0, 1, build_model(race), None)
        await session.commit()
    await engine.dispose()
    yield


@pytest.fixture(scope="session")
async def client(database: None) -> AsyncIterator[AsyncClient]:
    async with lifespan(app), AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c
