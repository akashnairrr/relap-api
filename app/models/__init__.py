"""Import every table here so Alembic's autogenerate sees them."""

from .base import Base
from .race_models import PrecomputeRun, Race, RaceModelRecord

__all__ = ["Base", "PrecomputeRun", "Race", "RaceModelRecord"]
