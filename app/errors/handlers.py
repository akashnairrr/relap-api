"""Global exception handlers: every error leaves the API as {detail, code, params, request_id}."""

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exception_handlers import http_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from loguru import logger
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import STATUS, DomainError, ErrorBody, ErrorCode


def _body(request: Request, code: ErrorCode, detail: str, params: dict[str, object] | None = None) -> JSONResponse:
    body = ErrorBody(
        detail=detail, code=code, params=params or {}, request_id=getattr(request.state, "request_id", None)
    )
    response = JSONResponse(status_code=STATUS[code], content=body.model_dump(mode="json"))
    retry_after = body.params.get("retry_after")
    if isinstance(retry_after, int):
        response.headers["Retry-After"] = str(retry_after)
    return response


async def domain_error_handler(request: Request, exc: Exception) -> JSONResponse:
    if not isinstance(exc, DomainError):
        raise exc
    return _body(request, exc.code, exc.detail, exc.params)


async def validation_error_handler(request: Request, exc: Exception) -> JSONResponse:
    if not isinstance(exc, RequestValidationError):
        raise exc
    return _body(request, ErrorCode.VALIDATION_ERROR, "Invalid request", {"errors": jsonable_encoder(exc.errors())})


async def not_found_handler(request: Request, exc: Exception) -> JSONResponse | Response:
    """An address the API doesn't have gets the same body as every other error; other HTTP errors stay as they are."""
    if not isinstance(exc, StarletteHTTPException):
        raise exc
    if exc.status_code == 404:
        return _body(request, ErrorCode.NOT_FOUND, "There's nothing at this address.")
    return await http_exception_handler(request, exc)


async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.opt(exception=exc).error("Unhandled error")
    return _body(request, ErrorCode.INTERNAL_ERROR, "Something went wrong")


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(DomainError, domain_error_handler)
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    app.add_exception_handler(StarletteHTTPException, not_found_handler)
    app.add_exception_handler(Exception, unhandled_error_handler)
