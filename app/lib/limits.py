"""Limits on simulations, the API's one CPU-heavy call: a per-client rate limit and a cap on how many run at once."""

import asyncio
import math
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, Request

from app.errors import DomainError, ErrorCode

WINDOW = 60.0
MAX_CLIENTS = 10_000


def client_ip(request: Request) -> str:
    """The visitor's address. The site's proxy (Vercel) puts it first in X-Forwarded-For.

    A caller can fake that header, so this limit only slows down honest overuse; the cap on
    simulations running at once is what protects the server.
    """
    forwarded = request.headers.get("x-forwarded-for", "")
    first = forwarded.split(",")[0].strip()
    if first:
        return first[:64]
    return request.client.host if request.client else "unknown"


class RateLimiter:
    """Sliding one-minute window per client, kept in memory (one API instance)."""

    def __init__(self, per_minute: int, clock: Callable[[], float] = time.monotonic) -> None:
        self.per_minute = per_minute
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}

    def hit(self, key: str) -> int | None:
        """Counts a request. Returns None when allowed, else the seconds until the client may try again."""
        now = self._clock()
        if len(self._hits) > MAX_CLIENTS:
            self._forget_idle(now)
        hits = self._hits.setdefault(key, deque())
        while hits and now - hits[0] >= WINDOW:
            hits.popleft()
        if len(hits) >= self.per_minute:
            return max(1, math.ceil(WINDOW - (now - hits[0])))
        hits.append(now)
        return None

    def _forget_idle(self, now: float) -> None:
        for key in [k for k, v in self._hits.items() if not v or now - v[-1] >= WINDOW]:
            del self._hits[key]


class SimulationGate:
    """Lets at most `limit` simulations run at once; a request waits up to `wait` seconds for a free slot."""

    def __init__(self, limit: int, wait: float) -> None:
        self._slots = asyncio.Semaphore(limit)
        self.wait = wait

    @asynccontextmanager
    async def slot(self) -> AsyncIterator[None]:
        try:
            await asyncio.wait_for(self._slots.acquire(), timeout=self.wait)
        except TimeoutError:
            raise DomainError(
                ErrorCode.BUSY, "ReLap is busy right now. Try again in a few seconds.", {"retry_after": 5}
            ) from None
        try:
            yield
        finally:
            self._slots.release()


def check_simulate_rate(request: Request) -> None:
    limiter: RateLimiter = request.app.state.simulate_limiter
    retry_after = limiter.hit(client_ip(request))
    if retry_after is not None:
        raise DomainError(
            ErrorCode.RATE_LIMITED,
            "That's a lot of what-ifs in a minute. Try again shortly.",
            {"retry_after": retry_after},
        )


def get_simulation_gate(request: Request) -> SimulationGate:
    gate: SimulationGate = request.app.state.simulation_gate
    return gate


SimulateRateLimit = Depends(check_simulate_rate)
SimulationGateDep = Annotated[SimulationGate, Depends(get_simulation_gate)]
