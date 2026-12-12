"""Test setup: env vars are set before the app is imported, then the API runs against a real Postgres."""

import asyncio
import datetime as dt
import os
from collections.abc import AsyncIterator

os.environ["ENVIRONMENT"] = "test"
os.environ["REFIT_ON_START"] = "false"  # tests call the refit themselves
os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://sim:sim@localhost:5433/relap_test")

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
from app.services.simulator import NonStarter, build_model
from app.tests.synthetic import make_test_race


@pytest.fixture(scope="session")
async def database() -> AsyncIterator[None]:
    """Fresh schema from the migrations: 2021 has a ready race, a failed one, a not-loaded one and an upcoming one."""
    engine = make_engine(get_settings())
    async with engine.begin() as conn:
        await conn.execute(text("DROP SCHEMA public CASCADE"))
        await conn.execute(text("CREATE SCHEMA public"))
    await engine.dispose()
    # Alembic runs its own event loop, so run it in a thread
    await asyncio.to_thread(command.upgrade, Config(str(ROOT / "alembic.ini")), "head")

    engine = make_engine(get_settings())
    async with make_sessionmaker(engine)() as session:
        race = make_test_race()
        race.non_starters = [NonStarter(code="DNS", name="Dee Enness", team="Backmarker", status="Did not start")]
        await race_store.upsert_race(session, season=2021, rnd=1, event_name=race.event_name)
        await race_store.save_model(session, 2021, 1, build_model(race), None)
        await race_store.upsert_race(session, season=2021, rnd=2, event_name="Failed Grand Prix")
        await race_store.log_run(session, 2021, 2, ok=False, message="ValueError: no laps")
        await race_store.upsert_race(session, season=2021, rnd=3, event_name="Skipped Grand Prix")
        future = dt.datetime.now(dt.UTC).date() + dt.timedelta(days=30)
        await race_store.upsert_race(session, season=2021, rnd=4, event_name="Future Grand Prix", race_date=future)
        await session.commit()
    await engine.dispose()
    yield


@pytest.fixture(scope="session")
async def client(database: None) -> AsyncIterator[AsyncClient]:
    async with lifespan(app), AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c
