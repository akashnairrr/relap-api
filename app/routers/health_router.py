from fastapi import APIRouter

from app.actions.health_actions import check_health
from app.errors import ERRORS
from app.lib.db import SessionDep
from app.models.race_crud_models import HealthOut

router = APIRouter(prefix="/api", tags=["health"], responses=ERRORS)


@router.get("/health")
async def health(session: SessionDep) -> HealthOut:
    return await check_health(session)
