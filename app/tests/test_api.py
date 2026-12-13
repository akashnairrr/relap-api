"""API tests against the real database, with the made-up test race as 2021 round 1."""

import pytest
from httpx import AsyncClient

pytestmark = pytest.mark.integration


async def test_health(client: AsyncClient):
    r = await client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["ok"] is True
    assert "x-request-id" in r.headers


async def test_seasons_start_at_2018_and_open_on_one_with_races(client: AsyncClient):
    body = (await client.get("/api/seasons")).json()
    assert body["seasons"][-1] == 2018
    assert body["default_season"] == 2021
    assert "2018" in body["note"]


async def test_races_before_2018_are_left_out(client: AsyncClient):
    body = (await client.get("/api/races", params={"season": 2016})).json()
    assert body["races"] == []


async def test_race_list_says_why_a_race_cant_be_picked(client: AsyncClient):
    races = (await client.get("/api/races", params={"season": 2021})).json()["races"]
    assert [r["status"] for r in races] == ["ready", "failed", "not_loaded", "upcoming"]


async def test_race_detail(client: AsyncClient):
    detail = (await client.get("/api/races/2021/1")).json()
    assert detail["total_laps"] == 52
    assert len(detail["drivers"]) == 21
    assert detail["compounds"] == ["SOFT", "MEDIUM", "HARD"]
    assert detail["estimated_compounds"] == []
    life = detail["model"]["tyre_life"]
    assert set(life) == {"SOFT", "MEDIUM", "HARD"} and life["SOFT"] < life["MEDIUM"] < life["HARD"]


async def test_a_driver_with_no_laps_is_listed_but_cant_be_changed(client: AsyncClient):
    drivers = (await client.get("/api/races/2021/1")).json()["drivers"]
    dns = next(d for d in drivers if d["code"] == "DNS")
    assert dns["can_change"] is False
    assert dns["status"] == "Did not start"
    assert dns["laps"] == 0
    assert all(d["can_change"] for d in drivers if d["code"] != "DNS")

    stints = [
        {"compound": "MEDIUM", "start_lap": 1, "end_lap": 20},
        {"compound": "HARD", "start_lap": 21, "end_lap": 52},
    ]
    r = await client.post("/api/races/2021/1/simulate", json={"driver": "DNS", "stints": stints})
    assert r.status_code == 400
    body = r.json()
    assert body["code"] == "driver_has_no_laps"
    assert body["params"] == {"driver": "DNS", "status": "Did not start"}
    assert body["detail"].startswith("Dee Enness has no laps")


async def test_simulate_unchanged_matches_reality(client: AsyncClient):
    detail = (await client.get("/api/races/2021/1")).json()
    driver = detail["drivers"][0]
    stints = [{k: s[k] for k in ("compound", "start_lap", "end_lap")} for s in driver["real_stints"]]
    r = await client.post("/api/races/2021/1/simulate", json={"driver": driver["code"], "stints": stints})
    assert r.status_code == 200
    body = r.json()
    final = body["final"]
    assert final["sim_position"] == final["real_position"]
    assert abs(final["time_delta"]) < 1e-6
    assert body["rivals_react"] is True
    assert body["reactions"] == []

    r = await client.post(
        "/api/races/2021/1/simulate", json={"driver": driver["code"], "stints": stints, "rivals_react": False}
    )
    assert r.status_code == 200
    assert r.json()["rivals_react"] is False


async def test_errors_use_one_body_shape(client: AsyncClient):
    r = await client.get("/api/races/2021/99")
    assert r.status_code == 404
    body = r.json()
    assert body["code"] == "race_not_found"
    assert body["request_id"]

    r = await client.get("/api/races/2021/2")
    assert r.status_code == 404
    assert r.json()["code"] == "race_not_processed"

    detail = (await client.get("/api/races/2021/1")).json()
    driver = detail["drivers"][0]
    one_compound = [{"compound": "MEDIUM", "start_lap": 1, "end_lap": driver["laps"]}]
    r = await client.post("/api/races/2021/1/simulate", json={"driver": driver["code"], "stints": one_compound})
    assert r.status_code == 400
    assert r.json()["code"] == "invalid_strategy"

    r = await client.post("/api/races/2021/1/simulate", json={"driver": "XXX", "stints": one_compound})
    assert r.status_code == 404
    assert r.json()["code"] == "driver_not_in_race"
    assert r.json()["params"] == {"driver": "XXX"}

    r = await client.get("/api/nothing-here")
    assert r.status_code == 404
    assert r.json()["code"] == "not_found"
    assert r.json()["request_id"]

    r = await client.post("/api/races/2021/1/simulate", json={"driver": "XXX", "stints": []})
    assert r.status_code == 422
    assert r.json()["code"] == "validation_error"
