import datetime as dt

from app.config import Settings
from app.models.race_crud_models import SeasonsOut

FIRST_SEASON = 2018
DATA_NOTE = "Races before 2018 are left out: lap-by-lap tyre data only exists from the 2018 season on."


def list_seasons(settings: Settings) -> SeasonsOut:
    this_year = dt.datetime.now(dt.UTC).year
    return SeasonsOut(seasons=list(range(this_year, FIRST_SEASON - 1, -1)), demo=settings.SHOW_DEMO, note=DATA_NOTE)
