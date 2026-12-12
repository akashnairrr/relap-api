import datetime as dt

from sqlalchemy.ext.asyncio import AsyncSession

from app.models.race_crud_models import SeasonsOut
from app.services import race_store

FIRST_SEASON = 2018
DATA_NOTE = "Races before 2018 are left out: lap-by-lap tyre data only exists from the 2018 season on."


async def list_seasons(session: AsyncSession) -> SeasonsOut:
    this_year = dt.datetime.now(dt.UTC).year
    return SeasonsOut(
        seasons=list(range(this_year, FIRST_SEASON - 1, -1)),
        default_season=await race_store.latest_ready_season(session),
        note=DATA_NOTE,
    )
