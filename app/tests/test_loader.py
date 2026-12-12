"""Check the FastF1 conversion on a fake session shaped like FastF1's output."""

import pandas as pd
import pytest

from app.services.fastf1_loader import session_to_race
from app.services.simulator import LOADER_VERSION, build_model
from app.tests.synthetic import make_test_race

pytestmark = pytest.mark.unit

START = 3600.0  # race start, seconds into the session


class FakeSession:
    def __init__(self, race):
        rows = []
        for d in race.drivers:
            prev = 0.0
            for lap in d.laps:
                rows.append(
                    {
                        "Driver": d.code,
                        "LapNumber": float(lap.lap),
                        "Time": pd.Timedelta(seconds=START + lap.time),
                        "LapTime": pd.NaT if lap.lap == 1 else pd.Timedelta(seconds=lap.time - prev),
                        "LapStartTime": pd.Timedelta(seconds=START + prev),
                        "Compound": lap.compound,
                        "TyreLife": float(lap.tyre_age),
                        "Stint": float(lap.stint),
                        "PitInTime": pd.Timedelta(seconds=START + lap.time - 10) if lap.pit_in else pd.NaT,
                        "PitOutTime": pd.Timedelta(seconds=START + prev + 10) if lap.pit_out else pd.NaT,
                        "TrackStatus": "4" if lap.status == "sc" else "1",
                        "IsAccurate": not (lap.pit_in or lap.pit_out or lap.status == "sc" or lap.lap == 1),
                        "Position": float(lap.position) if lap.position else float("nan"),
                    }
                )
                prev = lap.time
        laps = pd.DataFrame(rows)
        # FastF1 often drops a lap's Time; make one go missing to test the fill.
        laps.loc[(laps["Driver"] == "ARL") & (laps["LapNumber"] == 10), "Time"] = pd.NaT
        self.laps = laps
        self.results = pd.DataFrame(
            [
                {
                    "Abbreviation": d.code,
                    "FullName": d.name,
                    "TeamName": d.team,
                    "GridPosition": float(d.grid),
                    "Position": float(d.finish_position),
                    "Status": d.status,
                }
                for d in race.drivers
            ]
        )
        self.event = pd.Series({"RoundNumber": 1, "EventName": race.event_name, "Location": race.circuit})
        self.total_laps = race.total_laps


def test_session_to_race_round_trip():
    original = make_test_race()
    race = session_to_race(FakeSession(original), season=2021)
    assert race.season == 2021
    assert len(race.drivers) == len(original.drivers)
    for a in original.drivers:
        b = race.driver(a.code)
        assert b.laps_completed == a.laps_completed
        assert [lap.pit_in for lap in a.laps] == [lap.pit_in for lap in b.laps]
        assert [lap.compound for lap in a.laps] == [lap.compound for lap in b.laps]
        for la, lb in zip(a.laps, b.laps, strict=True):
            assert abs(la.time - lb.time) < 1e-3
    assert race.non_starters == []
    assert race.loader_version == LOADER_VERSION
    model = build_model(race)
    assert model.quality["baseline"]["max_time_error"] == 0.0


def test_a_driver_in_the_result_with_no_laps_is_kept_as_a_non_starter():
    fake = FakeSession(make_test_race())
    extra = {"Abbreviation": "DNS", "FullName": "Dee Enness", "TeamName": "Backmarker", "Status": "Did not start"}
    fake.results = pd.concat([fake.results, pd.DataFrame([extra])], ignore_index=True)
    race = session_to_race(fake, season=2021)
    assert [d.code for d in race.drivers if d.code == "DNS"] == []
    assert [(n.code, n.status) for n in race.non_starters] == [("DNS", "Did not start")]
