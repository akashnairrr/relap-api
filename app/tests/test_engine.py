import copy
import json
from typing import Any

import pytest

from app.services.simulator import RaceModel, Stint, StrategyError, build_model, real_stints, simulate
from app.services.simulator.engine import MAX_REACTIONS, _race_context, _reaction_options, real_pass
from app.services.simulator.fit import (
    LIFE_RATIO,
    dirty_air_share,
    estimate_missing_compounds,
    gaps_ahead,
    offered_dry_compounds,
    set_tyre_life,
)
from app.services.simulator.model import DEFAULT_CLIFF, MAX_DROP_OFF
from app.tests.synthetic import (
    MIXED_TRUE,
    TRUE_PARAMS,
    make_late_safety_car_race,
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


@pytest.fixture(scope="module")
def late_sc():
    return build_model(make_late_safety_car_race())


def _queue_order_kept(model: RaceModel, res: dict[str, Any]) -> None:
    """On every safety-car lap, any two cars that aren't pitting keep their order from the lap before."""
    code = res["driver"]
    sc_laps = sorted({lap.lap for d in model.race.drivers for lap in d.laps if lap.status == "sc"})
    pits = {d.code: {lap.lap for lap in d.laps if lap.pit_in or lap.pit_out} for d in model.race.drivers}
    pits[code] = {r["lap"] for r in res["laps"] if r["sim_pit"]}
    for r in res["reactions"]:  # a rival that answers a stop pits on its new laps, not its old ones
        if r["from_lap"] is not None:
            pits[r["driver"]] -= {r["from_lap"], r["from_lap"] + 1}
        pits[r["driver"]] |= {r["lap"], r["lap"] + 1}
    pos = {c: v["sim"] for c, v in res["positions"].items()}
    for n in sc_laps:
        cars = [c for c in pos if pos[c][n - 1] and pos[c][n - 2] and n not in pits[c]]
        for a in cars:
            for b in cars:
                if (pos[a][n - 2] < pos[b][n - 2]) != (pos[a][n - 1] < pos[b][n - 1]):
                    raise AssertionError(f"{a} and {b} swap places under the safety car on lap {n}")


def test_late_safety_car_race_replays_exactly(late_sc):
    assert late_sc.quality["baseline"]["max_time_error"] == 0.0
    assert late_sc.quality["baseline"]["position_mismatches"] == 0
    # The real race: ARL stays out on old hards and BEC, on new softs, passes on the last lap.
    assert late_sc.race.driver("BEC").finish_position == 1


def test_leader_who_pits_with_the_car_behind_under_a_safety_car_keeps_the_lead(late_sc):
    res = simulate(late_sc, "ARL", [Stint("MEDIUM", 1, 14), Stint("HARD", 15, 53), Stint("SOFT", 54, 58)])
    assert all(r["sim_position"] == 1 for r in res["laps"] if r["lap"] >= 50)
    assert res["final"]["sim_position"] == 1
    assert res["classification"][1]["code"] == "BEC"
    _queue_order_kept(late_sc, res)


def test_a_car_that_loses_places_in_the_pits_under_a_safety_car_stays_behind(late_sc):
    # CAS stops under the safety car too: it rejoins behind the cars that were close behind it and stays there.
    res = simulate(late_sc, "CAS", [Stint("MEDIUM", 1, 17), Stint("HARD", 18, 53), Stint("SOFT", 54, 58)])
    real_pos = res["laps"][52]["real_position"]
    assert res["laps"][56]["sim_position"] > real_pos
    _queue_order_kept(late_sc, res)


def test_nobody_passes_under_a_safety_car(model):
    for code, stints in [
        ("ARL", [Stint("SOFT", 1, 17), Stint("HARD", 18, 29), Stint("MEDIUM", 30, 52)]),
        ("HAN", [Stint("MEDIUM", 1, 25), Stint("HARD", 26, 52)]),
        ("ARL", [Stint("SOFT", 1, 17), Stint("MEDIUM", 18, 52)]),
    ]:
        _queue_order_kept(model, simulate(model, code, stints))


def test_rivals_moved_down_by_the_queue_keep_the_loss(late_sc):
    # ARL pits with BEC under the safety car, so ARL takes the lead slot and BEC drops back one slot.
    res = simulate(late_sc, "ARL", [Stint("MEDIUM", 1, 14), Stint("HARD", 15, 53), Stint("SOFT", 54, 58)])
    real = {d.code: {lap.lap: lap.time for lap in d.laps} for d in late_sc.race.drivers}
    sim_class = {r["code"]: r["sim_position"] for r in res["classification"]}
    real_class = {r["code"]: r["real_position"] for r in res["classification"]}
    assert sim_class["BEC"] == real_class["BEC"] + 1
    # Everyone but ARL keeps their real order behind ARL, so the queue moved nobody else.
    others = sorted((c for c in sim_class if c != "ARL"), key=lambda c: sim_class[c])
    assert others == sorted(others, key=lambda c: real_class[c])
    assert real["BEC"][58] < real["ARL"][58]


def test_a_rival_without_the_pace_stays_behind(model):
    # CAS stays out 12 laps longer: rivals that come up behind on fresher tyres need the track's overtaking threshold
    # to get past, and the ones without it stay behind.
    res = simulate(model, "CAS", [Stint("SOFT", 1, 28), Stint("MEDIUM", 29, 52)])
    assert res["defended"]
    pos = res["positions"]
    for d in res["defended"]:
        n = d["lap"]
        assert pos[d["driver"]]["sim"][n - 1] > pos["CAS"]["sim"][n - 1]
        assert d["loss"] > 0


def test_a_pass_from_the_real_race_needs_the_same_pace(model):
    # CAS passes IVE on lap 41 in the real race. With IVE on fresher hards from lap 26, CAS no longer has the pace.
    real = {d.code: {lap.lap: lap.time for lap in d.laps} for d in model.race.drivers}
    assert real_pass(real, "CAS", "IVE", 41)
    res = simulate(model, "IVE", [Stint("SOFT", 1, 25), Stint("HARD", 26, 52)])
    assert {"lap": 41, "driver": "CAS"} in [{"lap": d["lap"], "driver": d["driver"]} for d in res["defended"]]
    assert res["positions"]["CAS"]["sim"][40] > res["positions"]["IVE"]["sim"][40]


def test_dirty_air_share():
    assert dirty_air_share(None) == 0.0
    assert dirty_air_share(0.4) == 1.0
    assert dirty_air_share(1.75) == pytest.approx(0.5)
    assert dirty_air_share(3.0) == 0.0


def test_gaps_ahead():
    gaps = gaps_ahead({"A": {1: 100.0}, "B": {1: 100.6}, "C": {1: 103.0}, "D": {}}, 1)
    assert gaps == pytest.approx({"B": 0.6, "C": 2.4})


@pytest.fixture(scope="module")
def dirty():
    return build_model(make_test_race(dirty_air=0.3))


def test_fit_measures_dirty_air(model, dirty):
    assert abs(dirty.params.dirty_air - 0.3) < 0.08
    assert model.params.dirty_air < 0.1
    assert abs(dirty.params.fuel_per_lap - TRUE_PARAMS["fuel_per_lap"]) < 0.02


def test_unchanged_run_is_the_real_race_with_dirty_air(dirty):
    b = dirty.quality["baseline"]
    assert b["max_time_error"] == 0.0
    assert b["position_mismatches"] == 0


def test_dirty_air_costs_a_car_stuck_behind(dirty):
    # The same plan with and without dirty air: being held behind other cars costs more with it.
    stints = [Stint("SOFT", 1, 28), Stint("MEDIUM", 29, 52)]
    with_air = simulate(dirty, "CAS", stints)
    clean = copy.deepcopy(dirty)
    clean.params.dirty_air = 0.0
    without = simulate(clean, "CAS", stints)
    assert with_air["effects"]["traffic"] != without["effects"]["traffic"]


def test_cars_that_stop_together_under_a_safety_car_keep_their_gap(late_sc):
    # BEC really stops on laps 53 and 54 under the safety car. ARL stopping on the same laps drives the pit laps BEC
    # drove, so it rejoins as far ahead of BEC as it was before the stop.
    res = simulate(late_sc, "ARL", [Stint("MEDIUM", 1, 14), Stint("HARD", 15, 53), Stint("SOFT", 54, 58)])
    real = {d.code: {lap.lap: lap.time for lap in d.laps} for d in late_sc.race.drivers}
    rows = {r["lap"]: r for r in res["laps"]}
    for n in (53, 54):
        assert rows[n]["sim_lap_time"] == pytest.approx(real["BEC"][n] - real["BEC"][n - 1], abs=1e-3)
    assert res["positions"]["ARL"]["sim"][53] < res["positions"]["BEC"]["sim"][53]


@pytest.fixture(scope="module")
def late_sc_nobody_stops():
    return build_model(make_late_safety_car_race(bec_stops=False))


BEC_STOPS = [Stint("MEDIUM", 1, 14), Stint("HARD", 15, 53), Stint("SOFT", 54, 58)]


def test_a_leader_answers_a_safety_car_stop_that_takes_the_lead(late_sc_nobody_stops):
    # Nobody stops under the safety car in this race, and ARL wins. BEC stopping for softs takes the lead off ARL, so
    # ARL answers with a stop of its own on the same lap and keeps it.
    m = late_sc_nobody_stops
    assert m.race.driver("ARL").finish_position == 1
    alone = simulate(m, "BEC", BEC_STOPS, rivals_react=False)
    assert alone["reactions"] == []
    assert alone["final"]["sim_position"] == 1

    res = simulate(m, "BEC", BEC_STOPS)
    assert [(r["driver"], r["lap"], r["from_lap"], r["reason"]) for r in res["reactions"]] == [
        ("ARL", 53, None, "safety_car")
    ]
    assert res["reactions"][0]["positions_gained"] == 1
    assert [c["code"] for c in res["classification"][:2]] == ["ARL", "BEC"]
    assert "Arlington answers by stopping under the safety car too, on lap 53." in res["summary"]
    assert "can move a stop" in " ".join(res["confidence"]["notes"])
    _queue_order_kept(m, res)


def test_a_rival_that_already_stops_there_doesnt_react(late_sc):
    # The shape of Abu Dhabi 2021: BEC really stopped under the safety car, so when ARL stops with it, BEC has
    # nothing to answer with and ARL wins.
    res = simulate(late_sc, "ARL", BEC_STOPS)
    assert res["reactions"] == []
    assert res["final"]["sim_position"] == 1


def test_nobody_reacts_when_nothing_changes(model, late_sc_nobody_stops):
    for m in (model, late_sc_nobody_stops):
        for d in m.race.drivers:
            if d.laps_completed < 2:
                continue
            stints = [Stint(s["compound"], s["start_lap"], s["end_lap"]) for s in real_stints(d)]
            res = simulate(m, d.code, stints)
            assert res["unchanged"]
            assert res["reactions"] == []


def test_reactions_stay_within_the_limit_and_win_back_places(model):
    for d in model.race.drivers:
        rs = real_stints(d)
        if len(rs) < 2:
            continue
        for k in (2, 5, 8):
            end = rs[0]["end_lap"] - k
            stints = [Stint(rs[0]["compound"], 1, end), Stint(rs[1]["compound"], end + 1, rs[1]["end_lap"])]
            stints += [Stint(r["compound"], r["start_lap"], r["end_lap"]) for r in rs[2:]]
            try:
                res = simulate(model, d.code, stints)
            except StrategyError:
                continue
            assert len(res["reactions"]) <= MAX_REACTIONS
            assert all(r["positions_gained"] >= 0 and r["driver"] != d.code for r in res["reactions"])


def test_rivals_react_can_be_turned_off(late_sc_nobody_stops):
    on = simulate(late_sc_nobody_stops, "BEC", BEC_STOPS)
    off = simulate(late_sc_nobody_stops, "BEC", BEC_STOPS, rivals_react=False)
    assert on["rivals_react"] and not off["rivals_react"]
    assert off["reactions"] == []
    assert "Rivals reacting is off" in " ".join(off["confidence"]["notes"])


def test_reaction_options(model, late_sc_nobody_stops):
    # Covering on a green lap: CAS (soft to 16, medium to 33, soft) brings its stop on lap 33 forward to lap 27.
    ctx = _race_context(model)
    (cover, was), *rest = _reaction_options(ctx, "CAS", 26, under_sc=False)
    assert rest == []
    assert was == 33
    assert cover == [Stint("SOFT", 1, 16), Stint("MEDIUM", 17, 27), Stint("SOFT", 28, 52)]
    # No answer when it already stops next to that lap, or has no stop left to bring forward on a green lap.
    assert _reaction_options(ctx, "CAS", 17, under_sc=False) == []
    assert _reaction_options(ctx, "CAS", 40, under_sc=False) == []
    # Under a safety car with no stop left, ARL can add one, onto any dry compound.
    late = _race_context(late_sc_nobody_stops)
    options = _reaction_options(late, "ARL", 53, under_sc=True)
    assert all(was is None for _, was in options)
    assert {o[-1].compound for o, _ in options} == set(late_sc_nobody_stops.params.deg_per_lap)
    assert all(o[:2] == [Stint("MEDIUM", 1, 14), Stint("HARD", 15, 53)] and o[2].start_lap == 54 for o, _ in options)


def test_a_stop_under_the_safety_car_is_described_once(late_sc):
    res = simulate(late_sc, "ARL", BEC_STOPS)
    assert "stopping under the safety car costs next to nothing" in res["summary"]
    assert "gives back" not in res["summary"] and "the stops" not in res["summary"]


def test_reacting_rivals_are_quick(model):
    import time

    stints = [Stint("SOFT", 1, 12), Stint("HARD", 13, 52)]
    t = time.perf_counter()
    for _ in range(5):
        simulate(model, "ARL", stints)
    assert (time.perf_counter() - t) / 5 < 0.25


def test_drop_off_is_zero_up_to_life_and_grows_after(model):
    p = copy.deepcopy(model.params)
    p.tyre_life["SOFT"], p.cliff["SOFT"] = 20, DEFAULT_CLIFF
    assert p.drop_off("SOFT", 20) == 0.0
    assert p.drop_off("SOFT", 21) == pytest.approx(DEFAULT_CLIFF)
    assert p.drop_off("SOFT", 30) == pytest.approx(DEFAULT_CLIFF * 100)
    assert p.drop_off("SOFT", 80) == MAX_DROP_OFF
    assert p.tyre_term("SOFT", 30) - p.tyre_term("SOFT", 20) == pytest.approx(
        p.deg_per_lap["SOFT"] * 10 + DEFAULT_CLIFF * 100
    )
    assert p.drop_off("INTERMEDIATE", 99) == 0.0  # wet-weather tyres have no life


def test_tyre_life_covers_every_real_lap(model):
    p = model.params
    assert set(p.tyre_life) == {"SOFT", "MEDIUM", "HARD"}
    for d in model.race.drivers:
        for lap in d.laps:
            assert p.drop_off(lap.compound, lap.tyre_age) == 0.0
    # A compound's life is never shorter than its share of the medium's.
    for c, life in p.tyre_life.items():
        assert life >= LIFE_RATIO[c] * p.tyre_life["MEDIUM"] - 1


def test_a_compound_nobody_ran_gets_its_life_from_the_ratio(model):
    p = copy.deepcopy(model.params)
    race = copy.deepcopy(model.race)
    for d in race.drivers:  # as if nobody ran the hard
        for lap in d.laps:
            if lap.compound == "HARD":
                lap.compound = "UNKNOWN"
    set_tyre_life(race, p)
    assert p.tyre_life["HARD"] == round(LIFE_RATIO["HARD"] * p.tyre_life["MEDIUM"])


def test_a_long_soft_stint_drops_off(model):
    stints = [Stint("SOFT", 1, 40), Stint("HARD", 41, 52)]
    straight = copy.deepcopy(model)
    straight.params.tyre_life = {}
    with_drop = simulate(model, "ARL", stints)
    without = simulate(straight, "ARL", stints)
    assert with_drop["final"]["time_delta"] > without["final"]["time_delta"] + 20
    assert with_drop["final"]["sim_position"] > without["final"]["sim_position"]
    over = [r for r in with_drop["laps"] if r["drop_off"] > 0]
    assert over and over[0]["sim_tyre_age"] == model.params.tyre_life["SOFT"] + 1
    assert "drop-off" in with_drop["summary"]


def test_a_stint_within_life_is_unchanged_by_the_drop_off(model):
    stints = [Stint("SOFT", 1, 19), Stint("HARD", 20, 52)]
    straight = copy.deepcopy(model)
    straight.params.tyre_life = {}
    a, b = simulate(model, "ARL", stints), simulate(straight, "ARL", stints)
    assert a["final"] == b["final"]
    assert all(r["drop_off"] == 0 for r in a["laps"])
    assert "drop-off" not in a["summary"]


def test_a_model_stored_before_the_drop_off_still_loads(model):
    data = json.loads(json.dumps(model.to_dict()))
    del data["params"]["tyre_life"], data["params"]["cliff"]
    old = RaceModel.from_dict(data)
    assert old.params.tyre_life == {} and old.params.drop_off("SOFT", 60) == 0.0
    assert simulate(old, "ARL", [Stint("SOFT", 1, 40), Stint("HARD", 41, 52)])["final"]["laps"] == 52
