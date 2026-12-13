"""Postgres queries for races and fitted models. Every function takes an AsyncSession."""

import datetime as dt
from collections import OrderedDict
from typing import Any

from sqlalchemy import Integer, case, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import PrecomputeRun, Race, RaceModelRecord
from app.services.simulator import RaceModel

ENGINE_VERSION = "v1.5"


async def list_races(session: AsyncSession, season: int, today: dt.date) -> list[dict[str, Any]]:
    model_only = RaceModelRecord.quality["model_only"]
    last_ids = select(func.max(PrecomputeRun.id)).group_by(PrecomputeRun.season, PrecomputeRun.round)
    last_run = (
        select(PrecomputeRun.season, PrecomputeRun.round, PrecomputeRun.ok)
        .where(PrecomputeRun.id.in_(last_ids))
        .subquery()
    )
    status = case(
        (RaceModelRecord.fitted_at.is_not(None), "ready"),
        (Race.race_date >= today, "upcoming"),
        (last_run.c.ok.is_(False), "failed"),
        else_="not_loaded",
    )
    stmt = (
        select(
            Race.season,
            Race.round,
            Race.event_name,
            Race.country,
            Race.location,
            Race.race_date,
            status.label("status"),
            model_only["within_one"].astext.cast(Integer).label("within_one"),
            model_only["drivers"].astext.cast(Integer).label("drivers"),
        )
        .outerjoin(RaceModelRecord, (RaceModelRecord.season == Race.season) & (RaceModelRecord.round == Race.round))
        .outerjoin(last_run, (last_run.c.season == Race.season) & (last_run.c.round == Race.round))
        .where(Race.season == season)
        .order_by(Race.round)
    )
    rows = await session.execute(stmt)
    return [dict(row._mapping) for row in rows]


async def race_exists(session: AsyncSession, season: int, rnd: int) -> bool:
    stmt = select(Race.round).where(Race.season == season, Race.round == rnd)
    return (await session.execute(stmt)).first() is not None


async def latest_ready_season(session: AsyncSession) -> int | None:
    return (await session.execute(select(func.max(RaceModelRecord.season)))).scalar_one_or_none()


async def stale_models(session: AsyncSession) -> list[tuple[int, int]]:
    """Races whose stored model was fitted by an older engine than this one."""
    stmt = (
        select(RaceModelRecord.season, RaceModelRecord.round)
        .where(RaceModelRecord.engine_version != ENGINE_VERSION)
        .order_by(RaceModelRecord.season, RaceModelRecord.round)
    )
    return [(row.season, row.round) for row in await session.execute(stmt)]


async def stored_model(session: AsyncSession, season: int, rnd: int) -> tuple[dict[str, Any], str | None] | None:
    """The stored model JSON and the FastF1 version its race data came from."""
    stmt = select(RaceModelRecord.model, RaceModelRecord.fastf1_version).where(
        RaceModelRecord.season == season, RaceModelRecord.round == rnd
    )
    row = (await session.execute(stmt)).first()
    return None if row is None else (row.model, row.fastf1_version)


async def current_rounds(session: AsyncSession, season: int, loader_version: int) -> set[int]:
    """Rounds of a season already fitted by this engine from race data built by this loader."""
    stored_loader = RaceModelRecord.model["race"]["loader_version"].astext.cast(Integer)
    stmt = select(RaceModelRecord.round).where(
        RaceModelRecord.season == season,
        RaceModelRecord.engine_version == ENGINE_VERSION,
        func.coalesce(stored_loader, 1) >= loader_version,
    )
    return set((await session.execute(stmt)).scalars())


async def fitted_at(session: AsyncSession, season: int, rnd: int) -> dt.datetime | None:
    stmt = select(RaceModelRecord.fitted_at).where(RaceModelRecord.season == season, RaceModelRecord.round == rnd)
    return (await session.execute(stmt)).scalar_one_or_none()


class ModelCache:
    """Keeps recently used race models in memory, keyed by when they were fitted, so a refit is picked up."""

    def __init__(self, size: int) -> None:
        self.size = size
        self._items: OrderedDict[tuple[int, int, dt.datetime], RaceModel] = OrderedDict()

    async def get(self, session: AsyncSession, season: int, rnd: int) -> RaceModel | None:
        when = await fitted_at(session, season, rnd)
        if when is None:
            return None
        key = (season, rnd, when)
        if key in self._items:
            self._items.move_to_end(key)
            return self._items[key]
        stmt = select(RaceModelRecord.model).where(RaceModelRecord.season == season, RaceModelRecord.round == rnd)
        data = (await session.execute(stmt)).scalar_one()
        model = RaceModel.from_dict(data)
        self._items[key] = model
        while len(self._items) > self.size:
            self._items.popitem(last=False)
        return model


async def upsert_race(
    session: AsyncSession,
    *,
    season: int,
    rnd: int,
    event_name: str,
    country: str | None = None,
    location: str | None = None,
    race_date: dt.date | None = None,
) -> None:
    values = {
        "season": season,
        "round": rnd,
        "event_name": event_name,
        "country": country,
        "location": location,
        "race_date": race_date,
    }
    stmt = insert(Race).values(**values)
    stmt = stmt.on_conflict_do_update(
        index_elements=[Race.season, Race.round],
        set_={k: stmt.excluded[k] for k in ("event_name", "country", "location", "race_date")},
    )
    await session.execute(stmt)


async def save_model(
    session: AsyncSession, season: int, rnd: int, model: RaceModel, fastf1_version: str | None
) -> None:
    values = {
        "season": season,
        "round": rnd,
        "model": model.to_dict(),
        "quality": model.quality,
        "engine_version": ENGINE_VERSION,
        "fastf1_version": fastf1_version,
    }
    stmt = insert(RaceModelRecord).values(**values)
    stmt = stmt.on_conflict_do_update(
        index_elements=[RaceModelRecord.season, RaceModelRecord.round],
        set_={
            "model": stmt.excluded.model,
            "quality": stmt.excluded.quality,
            "engine_version": stmt.excluded.engine_version,
            "fastf1_version": stmt.excluded.fastf1_version,
            "fitted_at": dt.datetime.now(dt.UTC),
        },
    )
    await session.execute(stmt)


async def log_run(session: AsyncSession, season: int, rnd: int | None, *, ok: bool, message: str) -> None:
    session.add(PrecomputeRun(season=season, round=rnd, ok=ok, message=message[:2000]))
    await session.flush()
