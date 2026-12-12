"""API tests against the real database, with the demo race."""

import pytest
from httpx import AsyncClient

pytestmark = pytest.mark.integration


async def test_health(client: AsyncClient):
    r = await client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["ok"] is True
    assert "x-request-id" in r.headers


async def test_seasons_start_at_2018(client: AsyncClient):
    body = (await client.get("/api/seasons")).json()
    assert body["seasons"][-1] == 2018
    assert body["demo"] is True
    assert "2018" in body["note"]


async def test_races_before_2018_are_left_out(client: AsyncClient):
    body = (await client.get("/api/races", params={"season": 2016})).json()
    assert body["races"] == []


async def test_demo_race_listed_and_detail(client: AsyncClient):
    races = (await client.get("/api/races", params={"season": 0})).json()["races"]
    assert races[0]["available"] is True
    detail = (await client.get("/api/races/0/1")).json()
    assert detail["total_laps"] == 52
    assert len(detail["drivers"]) == 20


async def test_simulate_unchanged_matches_reality(client: AsyncClient):
    detail = (await client.get("/api/races/0/1")).json()
    driver = detail["drivers"][0]
    stints = [{k: s[k] for k in ("compound", "start_lap", "end_lap")} for s in driver["real_stints"]]
    r = await client.post("/api/races/0/1/simulate", json={"driver": driver["code"], "stints": stints})
    assert r.status_code == 200
    final = r.json()["final"]
    assert final["sim_position"] == final["real_position"]
    assert abs(final["time_delta"]) < 1e-6


async def test_errors_use_one_body_shape(client: AsyncClient):
    r = await client.get("/api/races/2021/99")
    assert r.status_code == 404
    body = r.json()
    assert body["code"] == "race_not_processed"
    assert body["request_id"]

    detail = (await client.get("/api/races/0/1")).json()
    driver = detail["drivers"][0]
    one_compound = [{"compound": "MEDIUM", "start_lap": 1, "end_lap": driver["laps"]}]
    r = await client.post("/api/races/0/1/simulate", json={"driver": driver["code"], "stints": one_compound})
    assert r.status_code == 400
    assert r.json()["code"] == "invalid_strategy"

    r = await client.post("/api/races/0/1/simulate", json={"driver": "XXX", "stints": one_compound})
    assert r.json()["code"] == "driver_not_in_race"

    r = await client.post("/api/races/0/1/simulate", json={"driver": "XXX", "stints": []})
    assert r.status_code == 422
    assert r.json()["code"] == "validation_error"
