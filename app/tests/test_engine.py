import copy
import json

import pytest

from app.services.simulator import RaceModel, Stint, StrategyError, build_model, real_stints, simulate
from app.services.simulator.fit import estimate_missing_compounds, offered_dry_compounds
from app.tests.synthetic import (
    MIXED_TRUE,
    TRUE_PARAMS,
    make_mixed_race,
    make_test_race,
    mixed_slick_level,
    mixed_wet_level,
)

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def model():
    return build_model(make_test_race())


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
    m = build_model(make_test_race())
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


def test_leader_loses_a_gap_built_before_a_safety_car(model):
    # ARL leads; faster tyres open a gap before the lap 30-32 safety car, which the queue then closes.
    res = simulate(model, "ARL", [Stint("SOFT", 1, 17), Stint("MEDIUM", 18, 52)])
    before, sc_end = res["laps"][28], res["laps"][31]
    assert before["sim_position"] == 1 and before["gap_to_real"] < -3
    assert sc_end["sim_position"] == 1
    assert sc_end["sim_gap_behind"] <= model.params.sc_queue_gap + 1e-6
    assert res["effects"]["safety_car"] > 3


def test_a_compound_nobody_ran_is_estimated_from_its_neighbours(model):
    p = copy.deepcopy(model.params)
    del p.deg_per_lap["MEDIUM"], p.compound_offset["MEDIUM"]
    estimate_missing_compounds(2021, p)
    assert p.estimated_compounds == ["MEDIUM"]
    assert p.compound_offset["MEDIUM"] == pytest.approx((p.compound_offset["SOFT"] + p.compound_offset["HARD"]) / 2)
    assert p.deg_per_lap["MEDIUM"] == pytest.approx((p.deg_per_lap["SOFT"] + p.deg_per_lap["HARD"]) / 2)

    p = copy.deepcopy(model.params)
    del p.deg_per_lap["SOFT"], p.compound_offset["SOFT"]
    estimate_missing_compounds(2021, p)
    off = p.compound_offset
    assert off["SOFT"] == pytest.approx(off["MEDIUM"] - (off["HARD"] - off["MEDIUM"]))


def test_offered_dry_compounds():
    assert offered_dry_compounds(2024, ["SOFT", "HARD"]) == ["SOFT", "MEDIUM", "HARD"]
    assert offered_dry_compounds(2018, ["ULTRASOFT", "SOFT"]) == ["ULTRASOFT", "SUPERSOFT", "SOFT"]


@pytest.fixture(scope="module")
def mixed():
    return build_model(make_mixed_race())


def test_drying_race_prices_slicks_against_inters_from_the_field(mixed):
    p = mixed.params
    assert p.changing_conditions
    assert mixed.quality["baseline"]["max_time_error"] == 0.0
    code = mixed.race.drivers[0].code
    for lap in (12, 15, 18):
        predicted = p.lap_time(code, lap, "MEDIUM", 3) - p.lap_time(code, lap, "INTERMEDIATE", lap)
        true = (mixed_slick_level(lap) + MIXED_TRUE["deg"]["MEDIUM"] * 3) - (
            mixed_wet_level(lap) + MIXED_TRUE["deg"]["INTERMEDIATE"] * lap
        )
        assert predicted == pytest.approx(true, abs=0.3)


def test_switching_to_slicks_at_the_crossover_gains_time(mixed):
    # SAN really switched late, on lap 19
    res = simulate(mixed, "SAN", [Stint("INTERMEDIATE", 1, 14), Stint("MEDIUM", 15, 40)])
    assert res["final"]["time_delta"] < -10
    assert any("Conditions changed" in n for n in res["confidence"]["notes"])


def test_no_swap_where_the_field_ran_only_one_kind_of_tyre(mixed):
    with pytest.raises(StrategyError, match=r"Nobody ran slicks next to intermediates on lap 6,.*laps 12 to 18\."):
        simulate(mixed, "SAN", [Stint("INTERMEDIATE", 1, 5), Stint("MEDIUM", 6, 40)])
    with pytest.raises(StrategyError, match="Nobody ran intermediates next to slicks on lap 20"):
        simulate(mixed, "SAN", [Stint("INTERMEDIATE", 1, 10), Stint("INTERMEDIATE", 11, 40)])


def test_retiring_into_the_pits_keeps_the_real_race_exact():
    race = make_test_race()
    kov = race.driver("KOV")  # retires after lap 18
    kov.laps[-1].pit_in = True
    for also_out in (False, True):  # FastF1 sometimes flags that lap as an out-lap too
        kov.laps[-1].pit_out = also_out
        m = build_model(race)
        stints = [Stint(s["compound"], s["start_lap"], s["end_lap"]) for s in real_stints(kov)]
        res = simulate(m, "KOV", stints)
        assert all(r["gap_to_real"] == 0 for r in res["laps"])
        assert m.quality["baseline"]["max_time_error"] == 0.0
