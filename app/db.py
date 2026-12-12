"""Postgres access. DATABASE_URL defaults to the docker compose database."""
from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import psycopg
from psycopg.rows import dict_row

ENGINE_VERSION = "v1.0"


def _load_dotenv() -> None:
    """Read KEY=value lines from .env in the repo root, without overriding the environment."""
    path = Path(__file__).resolve().parent.parent / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()
DEFAULT_URL = "postgresql://sim:sim@localhost:5432/strategysim"


def database_url() -> str:
    return os.environ.get("DATABASE_URL", DEFAULT_URL)


@contextmanager
def connect() -> Iterator[psycopg.Connection]:
    with psycopg.connect(database_url(), row_factory=dict_row) as conn:
        yield conn


def init_db() -> None:
    sql = (Path(__file__).parent / "schema.sql").read_text()
    with connect() as conn:
        conn.execute(sql)


def upsert_race(conn, race: dict[str, Any]) -> None:
    conn.execute(
        """INSERT INTO races (season, round, event_name, country, location, race_date, is_demo)
           VALUES (%(season)s, %(round)s, %(event_name)s, %(country)s, %(location)s, %(race_date)s, %(is_demo)s)
           ON CONFLICT (season, round) DO UPDATE SET event_name = EXCLUDED.event_name,
             country = EXCLUDED.country, location = EXCLUDED.location,
             race_date = EXCLUDED.race_date, is_demo = EXCLUDED.is_demo""",
        {"country": None, "location": None, "race_date": None, "is_demo": False, **race},
    )


def save_model(conn, season: int, rnd: int, model: dict[str, Any], quality: dict[str, Any],
               fastf1_version: str | None) -> None:
    conn.execute(
        """INSERT INTO race_models (season, round, model, quality, engine_version, fastf1_version, fitted_at)
           VALUES (%s, %s, %s, %s, %s, %s, now())
           ON CONFLICT (season, round) DO UPDATE SET model = EXCLUDED.model, quality = EXCLUDED.quality,
             engine_version = EXCLUDED.engine_version, fastf1_version = EXCLUDED.fastf1_version,
             fitted_at = now()""",
        (season, rnd, json.dumps(model), json.dumps(quality), ENGINE_VERSION, fastf1_version),
    )


def log_run(conn, season: int, rnd: int | None, ok: bool, message: str) -> None:
    conn.execute("INSERT INTO precompute_runs (season, round, ok, message) VALUES (%s, %s, %s, %s)",
                 (season, rnd, ok, message[:2000]))
