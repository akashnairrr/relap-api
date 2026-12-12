"""The startup refit and the precompute skip, against the real database."""

import pytest
from sqlalchemy import update

from app.config import get_settings
from app.lib.db import make_engine, make_sessionmaker
from app.models import RaceModelRecord
from app.services import race_store
from app.services.refit import refit_stale

pytestmark = pytest.mark.integration


async def test_races_fitted_by_an_older_engine_are_refitted_from_stored_data(database: None):
    engine = make_engine(get_settings())
    sessions = make_sessionmaker(engine)
    try:
        async with sessions() as session:
            await session.execute(update(RaceModelRecord).values(engine_version="v0"))
            await session.commit()
            assert await race_store.stale_models(session) == [(2021, 1)]
            assert await race_store.current_rounds(session, 2021, 1) == set()

        assert await refit_stale(sessions) == 1

        async with sessions() as session:
            assert await race_store.stale_models(session) == []
            # The stored test race was built by loader 1, so only a loader-1 run counts it as current
            assert await race_store.current_rounds(session, 2021, 1) == {1}
            assert await race_store.current_rounds(session, 2021, 2) == set()
            stored = await race_store.stored_model(session, 2021, 1)
            assert stored is not None
            assert [n["code"] for n in stored[0]["race"]["non_starters"]] == ["DNS"]
        assert await refit_stale(sessions) == 0
    finally:
        await engine.dispose()
