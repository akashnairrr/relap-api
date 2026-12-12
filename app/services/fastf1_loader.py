"""Turn a FastF1 race session into the simulator's RaceData.

This is the only module that imports FastF1. It needs network access to the
F1 timing servers and the jolpica API the first time a race is loaded; after
that FastF1's cache serves it.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Protocol, cast

import fastf1
import pandas as pd
from fastf1.core import Session

from app.services.simulator.model import (
    GREEN,
    LOADER_VERSION,
    RED,
    SC,
    UNKNOWN_COMPOUNDS,
    VSC,
    YELLOW,
    DriverData,
    Lap,
    NonStarter,
    RaceData,
)

FIRST_SEASON = 2018


class RaceSession(Protocol):
    """The parts of a FastF1 race session that the conversion reads."""

    @property
    def laps(self) -> pd.DataFrame: ...
    @property
    def results(self) -> pd.DataFrame: ...
    @property
    def event(self) -> pd.Series: ...
    @property
    def total_laps(self) -> int | None: ...


def _status(track_status: object) -> str:
    s = (
        ""
        if track_status is None or (isinstance(track_status, float) and math.isnan(track_status))
        else str(track_status)
    )
    if "5" in s:
        return RED
    if "4" in s:
        return SC
    if "6" in s or "7" in s:
        return VSC
    if "2" in s:
        return YELLOW
    return GREEN


def _secs(td: object) -> float | None:
    if td is None or pd.isna(td):
        return None
    if not isinstance(td, pd.Timedelta | str | float | int):
        raise TypeError(f"Not a duration: {td!r}")
    return float(pd.Timedelta(td).total_seconds())


def _compound(value: object) -> str | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    v = str(value).strip().upper()
    return None if v in UNKNOWN_COMPOUNDS or v == "NAN" else v


def enable_cache(cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_dir))
    return cache_dir


def load_session(season: int, race: int | str) -> Session:
    if season < FIRST_SEASON:
        raise ValueError(f"Only races from {FIRST_SEASON} on have lap-by-lap tyre data.")
    session = fastf1.get_session(season, race, "R")
    session.load(laps=True, telemetry=False, weather=False, messages=False)
    return session


def session_to_race(session: RaceSession, season: int) -> RaceData:
    laps = session.laps
    if len(laps) == 0:
        raise ValueError("FastF1 returned no laps for this race.")
    results = session.results
    event = session.event

    lap1 = laps[laps["LapNumber"] == 1]
    t0 = lap1["LapStartTime"].min()
    if pd.isna(t0):
        t0 = (lap1["Time"] - lap1["LapTime"]).min()
    t0 = _secs(t0) or 0.0

    total_laps = int(getattr(session, "total_laps", None) or laps["LapNumber"].max())

    # Track status per lap number, taken across the field.
    status_by_lap: dict[int, str] = {}
    rank = {GREEN: 0, YELLOW: 1, VSC: 2, SC: 3, RED: 4}
    for n, grp in laps.groupby("LapNumber"):
        worst = GREEN
        for ts in grp["TrackStatus"]:
            s = _status(ts)
            if rank[s] > rank[worst]:
                worst = s
        status_by_lap[int(cast(float, n))] = worst

    drivers: list[DriverData] = []
    for code, dl in laps.groupby("Driver"):
        dl = dl.sort_values("LapNumber")
        res = results[results["Abbreviation"] == code]
        r = res.iloc[0] if len(res) else None
        drivers.append(_driver(str(code), dl, r, t0, status_by_lap))

    unknown = sum(1 for d in drivers for lap in d.laps if lap.compound is None)
    total = sum(len(d.laps) for d in drivers) or 1
    race = RaceData(
        season=season,
        round=int(event["RoundNumber"]),
        event_name=str(event["EventName"]),
        circuit=str(event.get("Location", "")),
        total_laps=total_laps,
        drivers=drivers,
        non_starters=_non_starters(results, {d.code for d in drivers}),
        loader_version=LOADER_VERSION,
    )
    race.unknown_tyre_share = unknown / total
    return race


def _non_starters(results: pd.DataFrame, with_laps: set[str]) -> list[NonStarter]:
    """Drivers in the official result with no laps in the timing data: usually they didn't start."""
    out = []
    for _, r in results.iterrows():
        code = _text(r, "Abbreviation", "")
        if not code or code in with_laps:
            continue
        out.append(
            NonStarter(
                code=code,
                name=_text(r, "FullName", code),
                team=_text(r, "TeamName", ""),
                status=_text(r, "Status", "No lap data"),
            )
        )
    return out


def _text(r: pd.Series, key: str, default: str) -> str:
    v = r.get(key)
    return default if v is None or pd.isna(v) or not str(v).strip() else str(v)


def _driver(code: str, dl: pd.DataFrame, r: pd.Series | None, t0: float, status_by_lap: dict[int, str]) -> DriverData:
    rows: dict[int, dict[str, Any]] = {}
    prev_time = 0.0
    for _, x in dl.iterrows():
        n = int(x["LapNumber"])
        t = _secs(x["Time"])
        lt = _secs(x["LapTime"])
        if t is None and lt is not None:
            t = prev_time + lt + t0
        if t is None:
            continue
        t -= t0
        prev_time = t
        tl = x.get("TyreLife")
        rows[n] = {
            "time": t,
            "compound": _compound(x.get("Compound")),
            "tyre_age": None if tl is None or pd.isna(tl) else int(tl),
            "pit_in": not pd.isna(x.get("PitInTime")),
            "pit_out": n > 1 and not pd.isna(x.get("PitOutTime")),
            "status": status_by_lap.get(n, _status(x.get("TrackStatus"))),
            "accurate": bool(x.get("IsAccurate")) if not pd.isna(x.get("IsAccurate")) else False,
            "position": None if pd.isna(x.get("Position")) else int(x["Position"]),
        }
    if not rows:
        laps: list[Lap] = []
    else:
        last = max(rows)
        # Fill missing laps by interpolating race time, so laps run 1..last.
        known = sorted(rows)
        for n in range(1, last + 1):
            if n in rows:
                continue
            before = max([k for k in known if k < n], default=None)
            after = min([k for k in known if k > n], default=None)
            tb = rows[before]["time"] if before else 0.0
            nb = before or 0
            if after is None:
                continue
            ta = rows[after]["time"]
            rows[n] = {
                "time": tb + (ta - tb) * (n - nb) / (after - nb),
                "compound": rows[before]["compound"] if before else rows[after]["compound"],
                "tyre_age": None,
                "pit_in": False,
                "pit_out": False,
                "status": status_by_lap.get(n, GREEN),
                "accurate": False,
                "position": None,
            }
        laps = _with_stints(rows)

    def text(key: str, default: str) -> str:
        if r is None or key not in r or pd.isna(r[key]):
            return default
        return str(r[key])

    def number(key: str) -> int | None:
        if r is None or key not in r or pd.isna(r[key]):
            return None
        return int(float(str(r[key])))

    grid = number("GridPosition")
    return DriverData(
        code=code,
        name=text("FullName", code),
        team=text("TeamName", ""),
        grid=grid if grid is not None and grid > 0 else None,
        finish_position=number("Position"),
        status=text("Status", ""),
        laps=laps,
    )


def _with_stints(rows: dict[int, dict[str, Any]]) -> list[Lap]:
    """Stints split at in-laps; compound and tyre age filled within each stint."""
    ordered = sorted(rows)
    stint = 1
    groups: dict[int, list[int]] = {}
    for n in ordered:
        groups.setdefault(stint, []).append(n)
        if rows[n]["pit_in"]:
            stint += 1
    out: list[Lap] = []
    for s, ns in groups.items():
        comps = [rows[n]["compound"] for n in ns if rows[n]["compound"]]
        comp = max(set(comps), key=comps.count) if comps else None
        ages = [(n, rows[n]["tyre_age"]) for n in ns if rows[n]["tyre_age"] is not None]
        start_age = (ages[0][1] - (ages[0][0] - ns[0])) if ages else 1
        start_age = max(int(start_age), 1)
        for i, n in enumerate(ns):
            x = rows[n]
            out.append(
                Lap(
                    lap=n,
                    time=round(x["time"], 3),
                    compound=comp,
                    tyre_age=start_age + i,
                    stint=s,
                    pit_in=x["pit_in"],
                    pit_out=x["pit_out"],
                    status=x["status"],
                    accurate=x["accurate"],
                    position=x["position"],
                )
            )
    return out


def load_schedule(season: int) -> list[dict[str, Any]]:
    sched = fastf1.get_event_schedule(season, include_testing=False)
    out = []
    for _, e in sched.iterrows():
        date = e.get("Session5DateUtc") if "Session5DateUtc" in e else e.get("EventDate")
        if date is None or pd.isna(date):
            date = e.get("EventDate")
        out.append(
            {
                "season": season,
                "round": int(e["RoundNumber"]),
                "event_name": str(e["EventName"]),
                "country": str(e.get("Country", "")),
                "location": str(e.get("Location", "")),
                "race_date": pd.Timestamp(date).date() if date is not None and not pd.isna(date) else None,
            }
        )
    return out


def unknown_tyre_share(race: RaceData) -> float:
    return race.unknown_tyre_share


__all__ = ["enable_cache", "load_schedule", "load_session", "session_to_race", "unknown_tyre_share"]
