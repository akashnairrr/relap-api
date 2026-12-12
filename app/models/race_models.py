"""Persisted tables: the race list, one fitted model per race, and a log of data-job runs."""

import datetime as dt
from typing import Any

from sqlalchemy import Boolean, Date, DateTime, ForeignKeyConstraint, Integer, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from .base import Base


class Race(Base):
    __tablename__ = "races"

    season: Mapped[int] = mapped_column(Integer, primary_key=True)
    round: Mapped[int] = mapped_column(Integer, primary_key=True)
    event_name: Mapped[str] = mapped_column(Text)
    country: Mapped[str | None] = mapped_column(Text)
    location: Mapped[str | None] = mapped_column(Text)
    race_date: Mapped[dt.date | None] = mapped_column(Date)
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")


class RaceModelRecord(Base):
    """The fitted model for one race, stored as JSON (see services/simulator/model.py)."""

    __tablename__ = "race_models"
    __table_args__ = (ForeignKeyConstraint(["season", "round"], ["races.season", "races.round"], ondelete="CASCADE"),)

    season: Mapped[int] = mapped_column(Integer, primary_key=True)
    round: Mapped[int] = mapped_column(Integer, primary_key=True)
    model: Mapped[dict[str, Any]] = mapped_column(JSONB)
    quality: Mapped[dict[str, Any]] = mapped_column(JSONB)
    engine_version: Mapped[str] = mapped_column(Text)
    fastf1_version: Mapped[str | None] = mapped_column(Text)
    fitted_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class PrecomputeRun(Base):
    __tablename__ = "precompute_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    season: Mapped[int] = mapped_column(Integer)
    round: Mapped[int | None] = mapped_column(Integer)
    ok: Mapped[bool] = mapped_column(Boolean)
    message: Mapped[str | None] = mapped_column(Text)
    ran_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
