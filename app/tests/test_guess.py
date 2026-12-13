"""Guessing a stint's tyre when the timing data has no compound for it."""

import pytest

from app.services.simulator import RaceModel, build_model, real_stints, timing_doubts
from app.tests.synthetic import make_test_race

pytestmark = pytest.mark.unit


def _blank_longest_stint():
    race = make_test_race()
    d = race.drivers[3]
    stints = real_stints(d)
    s = max(stints, key=lambda x: x["end_lap"] - x["start_lap"])
    for lap in d.laps:
        if s["start_lap"] <= lap.lap <= s["end_lap"]:
            lap.compound = None
    return race, d.code, s


def test_a_stint_with_no_compound_is_guessed_from_its_lap_times():
    race, code, real = _blank_longest_stint()
    model = build_model(race)
    stint = next(s for s in real_stints(model.race.driver(code)) if s["start_lap"] == real["start_lap"])
    assert stint["compound"] == real["compound"]
    assert stint["estimated"] is True
    assert model.quality["guessed_tyres"] == [
        {"driver": code, "start_lap": real["start_lap"], "end_lap": real["end_lap"], "compound": real["compound"]}
    ]
    assert all(not s["estimated"] for d in model.race.drivers if d.code != code for s in real_stints(d))
    # The real race still replays exactly
    assert model.quality["baseline"]["max_time_error"] < 1e-6


def test_a_refit_from_stored_data_guesses_again():
    race, _, real = _blank_longest_stint()
    stored = RaceModel.from_dict(build_model(race).to_dict())
    refit = build_model(stored.race)
    assert refit.quality["guessed_tyres"][0]["compound"] == real["compound"]


def test_timing_is_doubted_only_far_from_the_official_finish():
    quality = {
        "data_check": {
            "differences": [
                {"code": "LEC", "official": 4, "on_the_road": 17},
                {"code": "SAI", "official": 5, "on_the_road": 4},
                {"code": "DNF", "official": None, "on_the_road": 20},
            ]
        }
    }
    assert timing_doubts(quality) == {"LEC": (4, 17)}
