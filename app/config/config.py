"""App settings, read from the environment or .env.dev. The app refuses to start if a required value is missing."""

from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Environment(StrEnum):
    LOCAL = "local"
    TEST = "test"
    DEV = "dev"
    STAGING = "staging"
    PROD = "prod"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env.dev", hide_input_in_errors=True, extra="ignore")

    ENVIRONMENT: Environment = Environment.LOCAL
    DATABASE_URL: SecretStr = Field(..., repr=False)
    DB_POOL_SIZE: int = Field(5, ge=1)
    DB_POOL_TIMEOUT: float = Field(5.0, gt=0)
    CORS_ORIGINS: list[str] = ["http://localhost:3000"]
    FASTF1_CACHE: Path = ROOT / ".fastf1-cache"
    MODEL_CACHE_SIZE: int = Field(32, ge=1)
    # On start, refit in the background any race fitted by an older engine, from its stored race data
    REFIT_ON_START: bool = True
    # Simulations each client may run per minute (see app/lib/limits.py for how a client is told apart)
    SIMULATE_PER_MINUTE: int = Field(30, ge=1)
    # Shared with the site (relap-web's API_PROXY_SECRET). Only a request carrying it may say which visitor it's for.
    PROXY_SECRET: SecretStr | None = Field(None, repr=False)
    # Simulations that may run at once; more wait up to SIMULATE_WAIT seconds, then get a 503
    SIMULATE_CONCURRENCY: int = Field(2, ge=1)
    SIMULATE_WAIT: float = Field(2.0, ge=0)

    @model_validator(mode="after")
    def _check(self) -> "Settings":
        url = self.DATABASE_URL.get_secret_value()
        if not url.startswith("postgresql+asyncpg://"):
            raise ValueError("DATABASE_URL must start with postgresql+asyncpg://")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()


def app_version() -> str:
    return (ROOT / "VERSION").read_text(encoding="utf-8").strip()
