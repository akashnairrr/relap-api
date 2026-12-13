"""Limits on simulations: per-client rate limit, cap on simulations at once, and request size caps."""

import asyncio
from collections.abc import Iterator
from typing import Any

import pytest
from httpx import AsyncClient

from app.lib.limits import CLIENT_IP_HEADER, PROXY_HEADER, RateLimiter, SimulationGate
from app.main import app

URL = "/api/races/2021/1/simulate"
SECRET = "test-proxy-secret"


def via_site(ip: str, secret: str = SECRET) -> dict[str, str]:
    """Headers the site adds when it forwards a visitor's request."""
    return {PROXY_HEADER: secret, CLIENT_IP_HEADER: ip}


async def _unchanged_body(client: AsyncClient) -> dict[str, Any]:
    driver = (await client.get("/api/races/2021/1")).json()["drivers"][0]
    return {"driver": driver["code"], "stints": driver["real_stints"], "rivals_react": False}


@pytest.fixture
def small_limits() -> Iterator[None]:
    limiter, gate, secret = app.state.simulate_limiter, app.state.simulation_gate, app.state.proxy_secret
    app.state.simulate_limiter = RateLimiter(2)
    app.state.simulation_gate = SimulationGate(1, wait=0.05)
    app.state.proxy_secret = SECRET
    yield
    app.state.simulate_limiter, app.state.simulation_gate, app.state.proxy_secret = limiter, gate, secret


@pytest.mark.unit
def test_rate_limiter_window() -> None:
    now = [0.0]
    limiter = RateLimiter(2, clock=lambda: now[0])
    assert limiter.hit("a") is None
    assert limiter.hit("a") is None
    assert limiter.hit("b") is None
    now[0] = 20.0
    assert limiter.hit("a") == 40
    now[0] = 60.0
    assert limiter.hit("a") is None


@pytest.mark.integration
@pytest.mark.usefixtures("small_limits")
async def test_too_many_simulations_from_one_visitor(client: AsyncClient) -> None:
    body = await _unchanged_body(client)
    me, other = via_site("203.0.113.7"), via_site("198.51.100.9")
    for _ in range(2):
        assert (await client.post(URL, json=body, headers=me)).status_code == 200
    r = await client.post(URL, json=body, headers=me)
    assert r.status_code == 429
    assert r.json()["code"] == "rate_limited"
    assert int(r.headers["Retry-After"]) >= 1
    assert (await client.post(URL, json=body, headers=other)).status_code == 200


@pytest.mark.integration
@pytest.mark.usefixtures("small_limits")
async def test_only_the_site_can_name_the_visitor(client: AsyncClient) -> None:
    """Without the site's secret, a made-up visitor address is ignored: direct callers share one limit."""
    body = await _unchanged_body(client)
    for ip in ("192.0.2.10", "192.0.2.11"):
        headers = {**via_site(ip, secret="guess"), "X-Forwarded-For": ip}
        assert (await client.post(URL, json=body, headers=headers)).status_code == 200
    r = await client.post(URL, json=body, headers={**via_site("192.0.2.12", secret="guess")})
    assert r.status_code == 429
    assert (await client.post(URL, json=body, headers=via_site("192.0.2.10"))).status_code == 200


@pytest.mark.integration
@pytest.mark.usefixtures("small_limits")
async def test_busy_when_every_slot_is_taken(client: AsyncClient) -> None:
    body = await _unchanged_body(client)
    gate: SimulationGate = app.state.simulation_gate
    held = asyncio.Event()
    release = asyncio.Event()

    async def hold() -> None:
        async with gate.slot():
            held.set()
            await release.wait()

    task = asyncio.create_task(hold())
    await held.wait()
    r = await client.post(URL, json=body, headers=via_site("192.0.2.1"))
    release.set()
    await task
    assert r.status_code == 503
    assert r.json()["code"] == "busy"
    assert r.headers["Retry-After"] == "5"


@pytest.mark.integration
async def test_oversized_input_is_refused(client: AsyncClient) -> None:
    stint = {"compound": "MEDIUM", "start_lap": 1, "end_lap": 10}
    for body in (
        {"driver": "X" * 50, "stints": [stint]},
        {"driver": "VER", "stints": [{**stint, "compound": "S" * 100}]},
        {"driver": "VER", "stints": [{**stint, "end_lap": 10_000}]},
        {"driver": "VER", "stints": [stint] * 7},
    ):
        r = await client.post(URL, json=body)
        assert r.status_code == 422, body
