import json

import pytest

from app.services.simulator import RaceModel, Stint, StrategyError, build_model, real_stints, simulate
from app.services.simulator.synthetic import TRUE_PARAMS, make_demo_race

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def model():
    return build_model(make_demo_race())


def test_fit_recovers_known_numbers(model):
    p = model.params
    assert abs(p.fuel_per_lap - TRUE_PARAMS["fuel_per_lap"]) < 0.02
    for c, true in TRUE_PARAMS["deg"].items():
        assert abs(p.deg_per_lap[c] - true) < 0.02
    assert abs(p.pit_in_loss + p.pit_out_loss - 22.0) < 1.5
    assert p.clean_mae < 0.3


def test_unchanged_run_is_the_real_race(model):
    b = model.quality["baseline"]
    assert b["max_time_error"] == 0.0
    assert b["position_mismatches"] == 0


def test_model_alone_is_close(model):
    assert model.quality["model_only"]["within_one_share"] >= 0.8


def test_rules():
    m = build_model(make_demo_race())
    with pytest.raises(StrategyError):
        simulate(m, "IVE", [Stint("SOFT", 1, 52)])
    with pytest.raises(StrategyError):
        simulate(m, "IVE", [Stint("SOFT", 1, 1), Stint("HARD", 2, 52)])
    with pytest.raises(StrategyError):
        simulate(m, "IVE", [Stint("SOFT", 1, 20), Stint("HARD", 22, 52)])
    with pytest.raises(StrategyError):
        simulate(m, "IVE", [Stint("WET", 1, 20), Stint("HARD", 21, 52)])


def test_extra_stop_costs_pit_time(model):
    d = model.race.driver("ARL")
    real = real_stints(d)
    assert len(real) == 2
    res = simulate(model, "ARL", [Stint("SOFT", 1, 17), Stint("MEDIUM", 18, 35), Stint("SOFT", 36, 52)])
    assert res["effects"]["pit_stops"] > 15
    assert res["effects"]["tyres"] < 0
    assert res["summary"]
    assert res["confidence"]["level"] in {"low", "medium", "high"}


def test_result_is_json_and_model_round_trips(model):
    res = simulate(model, "BEC", [Stint("MEDIUM", 1, 18), Stint("HARD", 19, 52)])
    json.dumps(res)
    again = RaceModel.from_dict(json.loads(json.dumps(model.to_dict())))
    res2 = simulate(again, "BEC", [Stint("MEDIUM", 1, 18), Stint("HARD", 19, 52)])
    assert res2["final"] == res["final"]
