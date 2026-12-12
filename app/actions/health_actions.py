from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import app_version
from app.models.race_crud_models import HealthOut
from app.services.race_store import ENGINE_VERSION


async def check_health(session: AsyncSession) -> HealthOut:
    await session.execute(text("SELECT 1"))
    return HealthOut(ok=True, version=app_version(), engine=ENGINE_VERSION)
