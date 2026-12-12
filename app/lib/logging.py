"""Send all logging through loguru, and keep query strings out of the access log."""

import logging
import re
import sys

from loguru import logger

_QUERY = re.compile(r"\?\S*")


class _InterceptHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        try:
            level: str | int = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno
        message = record.getMessage()
        if record.name == "uvicorn.access":
            message = _QUERY.sub("", message)
        logger.opt(depth=6, exception=record.exc_info).log(level, message)


def setup_logging(level: str = "INFO") -> None:
    logger.remove()
    logger.add(sys.stderr, level=level)
    logging.basicConfig(handlers=[_InterceptHandler()], level=0, force=True)
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access", "fastapi"):
        lg = logging.getLogger(name)
        lg.handlers = [_InterceptHandler()]
        lg.propagate = False
