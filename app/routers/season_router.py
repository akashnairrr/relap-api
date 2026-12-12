from fastapi import APIRouter

from app.actions.season_actions import list_seasons
from app.errors import ERRORS
from app.lib.db import SessionDep
from app.models.race_crud_models import SeasonsOut

router = APIRouter(prefix="/api/seasons", tags=["seasons"], responses=ERRORS)


@router.get("")
async def seasons(session: SessionDep) -> SeasonsOut:
    return await list_seasons(session)
