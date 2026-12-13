"""Builds the FastAPI app. The API never calls FastF1: it loads stored race models and runs the simulator."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware

from app.config import app_version, get_settings
from app.errors.handlers import register_error_handlers
from app.lib.lifespan import lifespan
from app.lib.limits import RateLimiter, SimulationGate
from app.lib.logging import setup_logging
from app.middleware.request_metadata import REQUEST_ID_HEADER, request_metadata
from app.routers import health_router, race_router, season_router
from app.services.race_store import ModelCache

settings = get_settings()
setup_logging()

app = FastAPI(title="ReLap API", version=app_version(), lifespan=lifespan)
app.state.model_cache = ModelCache(settings.MODEL_CACHE_SIZE)
app.state.simulate_limiter = RateLimiter(settings.SIMULATE_PER_MINUTE)
app.state.proxy_secret = settings.PROXY_SECRET.get_secret_value() if settings.PROXY_SECRET else None
app.state.simulation_gate = SimulationGate(settings.SIMULATE_CONCURRENCY, settings.SIMULATE_WAIT)

register_error_handlers(app)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
    expose_headers=[REQUEST_ID_HEADER],
)
app.add_middleware(BaseHTTPMiddleware, dispatch=request_metadata)

app.include_router(health_router.router)
app.include_router(season_router.router)
app.include_router(race_router.router)
