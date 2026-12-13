"""Domain errors. They carry a code and no HTTP status; the handlers in main.py map codes to statuses."""

from enum import StrEnum
from typing import Any

from pydantic import BaseModel


class ErrorCode(StrEnum):
    NOT_FOUND = "not_found"
    RACE_NOT_FOUND = "race_not_found"
    RACE_NOT_PROCESSED = "race_not_processed"
    DRIVER_NOT_IN_RACE = "driver_not_in_race"
    DRIVER_HAS_NO_LAPS = "driver_has_no_laps"
    INVALID_STRATEGY = "invalid_strategy"
    VALIDATION_ERROR = "validation_error"
    RATE_LIMITED = "rate_limited"
    BUSY = "busy"
    INTERNAL_ERROR = "internal_error"


STATUS: dict[ErrorCode, int] = {
    ErrorCode.NOT_FOUND: 404,
    ErrorCode.RACE_NOT_FOUND: 404,
    ErrorCode.RACE_NOT_PROCESSED: 404,
    ErrorCode.DRIVER_NOT_IN_RACE: 404,
    ErrorCode.DRIVER_HAS_NO_LAPS: 400,
    ErrorCode.INVALID_STRATEGY: 400,
    ErrorCode.VALIDATION_ERROR: 422,
    ErrorCode.RATE_LIMITED: 429,
    ErrorCode.BUSY: 503,
    ErrorCode.INTERNAL_ERROR: 500,
}


class DomainError(Exception):
    def __init__(self, code: ErrorCode, detail: str, params: dict[str, Any] | None = None) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail
        self.params = params or {}


class ErrorBody(BaseModel):
    detail: str
    code: ErrorCode
    params: dict[str, Any] = {}
    request_id: str | None = None


ERRORS: dict[int | str, dict[str, Any]] = {
    400: {"model": ErrorBody, "description": "The request breaks a rule"},
    404: {"model": ErrorBody, "description": "Not found"},
    422: {"model": ErrorBody, "description": "Invalid request body or parameters"},
    429: {"model": ErrorBody, "description": "Too many simulations from this client; see Retry-After"},
    500: {"model": ErrorBody, "description": "Unexpected error"},
    503: {"model": ErrorBody, "description": "Too many simulations running; see Retry-After"},
}

__all__ = ["ERRORS", "STATUS", "DomainError", "ErrorBody", "ErrorCode"]
