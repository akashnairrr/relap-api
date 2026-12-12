from typing import Annotated

from fastapi import Depends, Request

from app.config import Settings, get_settings
from app.services.race_store import ModelCache


def get_model_cache(request: Request) -> ModelCache:
    cache: ModelCache = request.app.state.model_cache
    return cache


SettingsDep = Annotated[Settings, Depends(get_settings)]
ModelCacheDep = Annotated[ModelCache, Depends(get_model_cache)]
