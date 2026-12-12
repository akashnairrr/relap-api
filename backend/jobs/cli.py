"""Command line for the data steps.

    python -m jobs.cli init-db                 create the tables
    python -m jobs.cli demo                    load the made-up demo race
    python -m jobs.cli schedule 2018 2026      fill the race list
    python -m jobs.cli race 2021 Spain         fit one race (round number or name)
    python -m jobs.cli season 2021             fit every finished race in a season

FastF1 needs internet access to its data servers the first time a race loads.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import traceback

from app import db
from strategysim import build_model
from strategysim.synthetic import make_demo_race


def _report(model) -> str:
    p, q = model.params, model.quality
    mo, b = q["model_only"], q["baseline"]
    lines = [
        f"{model.race.season} {model.race.event_name}: {len(model.race.drivers)} drivers, {model.race.total_laps} laps",
        f"  clean laps used: {p.n_clean_laps}, average error {p.clean_mae:.3f} s",
        f"  fuel: {p.fuel_per_lap:+.3f} s/lap",
        "  tyres: " + ", ".join(
            f"{c} {p.compound_offset.get(c, 0):+.2f} s, {p.deg_per_lap[c]:.3f} s/lap" for c in p.deg_per_lap),
        f"  pit loss: {p.pit_in_loss + p.pit_out_loss:.1f} s (under SC x{p.sc_pit_factor:.2f})",
        f"  no-change run: max time error {b['max_time_error']:.3f} s, {b['position_mismatches']} position mismatches",
        f"  model alone: {mo['within_one']}/{mo['drivers']} drivers within one place of their real finish",
    ]
    diffs = q["data_check"]["differences"]
    if diffs:
        lines.append(f"  {len(diffs)} drivers differ from the official result (usually penalties)")
    return "\n".join(lines)


def cmd_init_db(_args) -> None:
    db.init_db()
    print("Tables ready.")


def cmd_demo(_args) -> None:
    race = make_demo_race()
    model = build_model(race)
    with db.connect() as conn:
        db.upsert_race(conn, {"season": 0, "round": 1, "event_name": race.event_name,
                              "location": race.circuit, "is_demo": True})
        db.save_model(conn, 0, 1, model.to_dict(), model.quality, None)
    print(_report(model))


def cmd_schedule(args) -> None:
    from jobs.fastf1_loader import enable_cache, load_schedule
    enable_cache(args.cache)
    last = args.last or args.first
    with db.connect() as conn:
        for season in range(args.first, last + 1):
            events = load_schedule(season)
            for e in events:
                db.upsert_race(conn, e)
            print(f"{season}: {len(events)} races")


def _fit_one(conn, season: int, race_id, cache, json_out=None, allow_wet=False) -> bool:
    import fastf1
    from jobs.fastf1_loader import enable_cache, load_session, session_to_race, unknown_tyre_share
    enable_cache(cache)
    try:
        session = load_session(season, race_id)
        race = session_to_race(session, season)
        if unknown_tyre_share(race) > 0.05 and not allow_wet:
            raise ValueError("Wet or mixed-conditions race: v1 only covers dry races.")
        model = build_model(race)
        db.upsert_race(conn, {"season": season, "round": race.round, "event_name": race.event_name,
                              "location": race.circuit, "race_date": session.date.date() if session.date else None})
        db.save_model(conn, season, race.round, model.to_dict(), model.quality, fastf1.__version__)
        db.log_run(conn, season, race.round, True, "ok")
        conn.commit()
        if json_out:
            with open(json_out, "w") as f:
                json.dump(model.to_dict(), f)
        print(_report(model))
        return True
    except Exception as e:  # keep going through a season; record why a race failed
        conn.rollback()
        rnd = race_id if isinstance(race_id, int) else None
        db.log_run(conn, season, rnd, False, f"{type(e).__name__}: {e}")
        conn.commit()
        print(f"{season} {race_id}: skipped ({e})", file=sys.stderr)
        if not isinstance(e, ValueError):
            traceback.print_exc()
        return False


def cmd_race(args) -> None:
    race_id = int(args.race) if args.race.isdigit() else args.race
    with db.connect() as conn:
        ok = _fit_one(conn, args.season, race_id, args.cache, args.json_out, args.allow_wet)
    sys.exit(0 if ok else 1)


def cmd_season(args) -> None:
    from jobs.fastf1_loader import enable_cache, load_schedule
    enable_cache(args.cache)
    today = dt.date.today()
    done = 0
    with db.connect() as conn:
        for e in load_schedule(args.season):
            db.upsert_race(conn, e)
            conn.commit()
            if e["race_date"] and e["race_date"] >= today:
                continue
            done += _fit_one(conn, args.season, e["round"], args.cache)
    print(f"{done} races fitted for {args.season}.")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m jobs.cli")
    ap.add_argument("--cache", help="FastF1 cache folder (default backend/.fastf1-cache)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init-db").set_defaults(fn=cmd_init_db)
    sub.add_parser("demo").set_defaults(fn=cmd_demo)
    s = sub.add_parser("schedule")
    s.add_argument("first", type=int)
    s.add_argument("last", type=int, nargs="?")
    s.set_defaults(fn=cmd_schedule)
    r = sub.add_parser("race")
    r.add_argument("season", type=int)
    r.add_argument("race", help="round number or event name, e.g. 4 or Spain")
    r.add_argument("--json-out")
    r.add_argument("--allow-wet", action="store_true")
    r.set_defaults(fn=cmd_race)
    se = sub.add_parser("season")
    se.add_argument("season", type=int)
    se.set_defaults(fn=cmd_season)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
