"""The data job: loads races from FastF1, fits a model per race and stores it in Postgres.

    python -m app.scripts.precompute schedule 2018 2026    fill the race list
    python -m app.scripts.precompute race 2021 Spain       fit one race (round number or name)
    python -m app.scripts.precompute season 2021           fit every finished race in a season that isn't
                                                           already fitted by this engine and loader (--force: all)
    python -m app.scripts.precompute refit                 refit races fitted by an older engine, from the
                                                           stored race data (no FastF1, no network)

Create the tables first with `alembic upgrade head`. FastF1 needs internet access to its data
servers the first time a race loads; after that its cache serves it.
"""

import argparse
import asyncio
import datetime as dt
import json
import sys
from pathlib import Path

from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.lib.db import make_engine, make_sessionmaker
from app.services import race_store
from app.services.refit import refit_stale
from app.services.simulator import LOADER_VERSION, RaceModel, build_model


def report(model: RaceModel) -> str:
    p, q = model.params, model.quality
    mo, b = q["model_only"], q["baseline"]
    lines = [
        f"{model.race.season} {model.race.event_name}: {len(model.race.drivers)} drivers, {model.race.total_laps} laps",
        f"  clean laps used: {p.n_clean_laps}, average error {p.clean_mae:.3f} s",
        "  track: a level per lap for each kind of tyre run (changing conditions)"
        if p.changing_conditions
        else f"  fuel: {p.fuel_per_lap:+.3f} s/lap",
        "  tyres: "
        + ", ".join(
            f"{c} {p.compound_offset.get(c, 0):+.2f} s, {p.deg_per_lap[c]:.3f} s/lap"
            + (" (estimated)" if c in p.estimated_compounds else "")
            for c in p.deg_per_lap
        ),
        f"  pit loss: {p.pit_in_loss + p.pit_out_loss:.1f} s (under SC x{p.sc_pit_factor:.2f})",
        f"  no-change run: max time error {b['max_time_error']:.3f} s, {b['position_mismatches']} position mismatches",
        f"  model alone: {mo['within_one']}/{mo['drivers']} drivers within one place of their real finish",
    ]
    diffs = q["data_check"]["differences"]
    if diffs:
        lines.append(f"  {len(diffs)} drivers differ from the official result (usually penalties)")
    return "\n".join(lines)


async def load_schedule(session: AsyncSession, first: int, last: int) -> None:
    from app.services.fastf1_loader import load_schedule as fetch_schedule

    for season in range(first, last + 1):
        events = fetch_schedule(season)
        for e in events:
            await race_store.upsert_race(
                session,
                season=season,
                rnd=e["round"],
                event_name=e["event_name"],
                country=e["country"],
                location=e["location"],
                race_date=e["race_date"],
            )
        await session.commit()
        print(f"{season}: {len(events)} races")


async def fit_race(
    session: AsyncSession,
    season: int,
    race_id: int | str,
    json_out: Path | None = None,
    *,
    allow_unknown_tyres: bool = False,
) -> bool:
    import fastf1

    from app.services.fastf1_loader import load_session, session_to_race, unknown_tyre_share

    try:
        ff1_session = load_session(season, race_id)
        race = session_to_race(ff1_session, season)
        if unknown_tyre_share(race) > 0.05 and not allow_unknown_tyres:
            raise ValueError("Tyre data is missing for more than 5% of laps.")
        model = build_model(race)
        race_date = ff1_session.date.date() if ff1_session.date else None
        await race_store.upsert_race(
            session,
            season=season,
            rnd=race.round,
            event_name=race.event_name,
            location=race.circuit,
            race_date=race_date,
        )
        await race_store.save_model(session, season, race.round, model, fastf1.__version__)
        await race_store.log_run(session, season, race.round, ok=True, message="ok")
        await session.commit()
    except Exception as e:  # keep going through a season; record why a race failed
        await session.rollback()
        rnd = race_id if isinstance(race_id, int) else None
        await race_store.log_run(session, season, rnd, ok=False, message=f"{type(e).__name__}: {e}")
        await session.commit()
        if isinstance(e, ValueError):
            logger.warning("{} {}: skipped ({})", season, race_id, e)
        else:
            logger.exception("{} {}: failed", season, race_id)
        return False
    if json_out:
        await asyncio.to_thread(json_out.write_text, json.dumps(model.to_dict()), encoding="utf-8")
    print(report(model))
    return True


async def fit_season(session: AsyncSession, season: int, *, force: bool = False) -> int:
    from app.services.fastf1_loader import load_schedule as fetch_schedule

    today = dt.datetime.now(dt.UTC).date()
    current = set() if force else await race_store.current_rounds(session, season, LOADER_VERSION)
    done = skipped = 0
    for e in fetch_schedule(season):
        await race_store.upsert_race(
            session,
            season=season,
            rnd=e["round"],
            event_name=e["event_name"],
            country=e["country"],
            location=e["location"],
            race_date=e["race_date"],
        )
        await session.commit()
        if e["race_date"] is not None and e["race_date"] >= today:
            continue
        if e["round"] in current:
            skipped += 1
            continue
        done += await fit_race(session, season, e["round"])
    print(f"{done} races fitted for {season}." + (f" {skipped} were already up to date." if skipped else ""))
    return done


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m app.scripts.precompute")
    ap.add_argument("--cache", type=Path, help="FastF1 cache folder (default: FASTF1_CACHE setting)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("schedule")
    s.add_argument("first", type=int)
    s.add_argument("last", type=int, nargs="?")
    r = sub.add_parser("race")
    r.add_argument("season", type=int)
    r.add_argument("race", help="round number or event name, e.g. 4 or Spain")
    r.add_argument("--json-out", type=Path)
    r.add_argument("--allow-unknown-tyres", action="store_true")
    se = sub.add_parser("season")
    se.add_argument("season", type=int)
    se.add_argument("--force", action="store_true", help="load races that are already up to date again too")
    sub.add_parser("refit")
    return ap.parse_args(argv)


async def run(args: argparse.Namespace) -> int:
    settings = get_settings()
    from app.services.fastf1_loader import enable_cache

    engine = make_engine(settings)
    if args.cmd == "refit":
        try:
            print(f"{await refit_stale(make_sessionmaker(engine))} races refitted.")
        finally:
            await engine.dispose()
        return 0
    enable_cache(args.cache or settings.FASTF1_CACHE)
    try:
        async with make_sessionmaker(engine)() as session:
            if args.cmd == "schedule":
                await load_schedule(session, args.first, args.last or args.first)
            elif args.cmd == "race":
                race_id: int | str = int(args.race) if args.race.isdigit() else args.race
                ok = await fit_race(
                    session, args.season, race_id, args.json_out, allow_unknown_tyres=args.allow_unknown_tyres
                )
                return 0 if ok else 1
            else:
                await fit_season(session, args.season, force=args.force)
    finally:
        await engine.dispose()
    return 0


def main(argv: list[str] | None = None) -> None:
    sys.exit(asyncio.run(run(parse_args(argv))))


if __name__ == "__main__":
    main()
