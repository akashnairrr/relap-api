"""The data job: loads races from FastF1, fits a model per race and stores it in Postgres.

    python -m app.scripts.precompute demo                  load the made-up demo race
    python -m app.scripts.precompute schedule 2018 2026    fill the race list
    python -m app.scripts.precompute race 2021 Spain       fit one race (round number or name)
    python -m app.scripts.precompute season 2021           fit every finished race in a season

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
from app.services.simulator import RaceModel, build_model
from app.services.simulator.synthetic import make_demo_race


def report(model: RaceModel) -> str:
    p, q = model.params, model.quality
    mo, b = q["model_only"], q["baseline"]
    lines = [
        f"{model.race.season} {model.race.event_name}: {len(model.race.drivers)} drivers, {model.race.total_laps} laps",
        f"  clean laps used: {p.n_clean_laps}, average error {p.clean_mae:.3f} s",
        f"  fuel: {p.fuel_per_lap:+.3f} s/lap",
        "  tyres: "
        + ", ".join(f"{c} {p.compound_offset.get(c, 0):+.2f} s, {p.deg_per_lap[c]:.3f} s/lap" for c in p.deg_per_lap),
        f"  pit loss: {p.pit_in_loss + p.pit_out_loss:.1f} s (under SC x{p.sc_pit_factor:.2f})",
        f"  no-change run: max time error {b['max_time_error']:.3f} s, {b['position_mismatches']} position mismatches",
        f"  model alone: {mo['within_one']}/{mo['drivers']} drivers within one place of their real finish",
    ]
    diffs = q["data_check"]["differences"]
    if diffs:
        lines.append(f"  {len(diffs)} drivers differ from the official result (usually penalties)")
    return "\n".join(lines)


async def load_demo(session: AsyncSession) -> None:
    race = make_demo_race()
    model = build_model(race)
    await race_store.upsert_race(
        session, season=0, rnd=1, event_name=race.event_name, location=race.circuit, is_demo=True
    )
    await race_store.save_model(session, 0, 1, model, None)
    await session.commit()
    print(report(model))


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
    session: AsyncSession, season: int, race_id: int | str, json_out: Path | None = None, *, allow_wet: bool = False
) -> bool:
    import fastf1

    from app.services.fastf1_loader import load_session, session_to_race, unknown_tyre_share

    try:
        ff1_session = load_session(season, race_id)
        race = session_to_race(ff1_session, season)
        if unknown_tyre_share(race) > 0.05 and not allow_wet:
            raise ValueError("Wet or mixed-conditions race: v1 only covers dry races.")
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


async def fit_season(session: AsyncSession, season: int) -> int:
    from app.services.fastf1_loader import load_schedule as fetch_schedule

    today = dt.datetime.now(dt.UTC).date()
    done = 0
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
        done += await fit_race(session, season, e["round"])
    print(f"{done} races fitted for {season}.")
    return done


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m app.scripts.precompute")
    ap.add_argument("--cache", type=Path, help="FastF1 cache folder (default: FASTF1_CACHE setting)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo")
    s = sub.add_parser("schedule")
    s.add_argument("first", type=int)
    s.add_argument("last", type=int, nargs="?")
    r = sub.add_parser("race")
    r.add_argument("season", type=int)
    r.add_argument("race", help="round number or event name, e.g. 4 or Spain")
    r.add_argument("--json-out", type=Path)
    r.add_argument("--allow-wet", action="store_true")
    se = sub.add_parser("season")
    se.add_argument("season", type=int)
    return ap.parse_args(argv)


async def run(args: argparse.Namespace) -> int:
    settings = get_settings()
    if args.cmd != "demo":
        from app.services.fastf1_loader import enable_cache

        enable_cache(args.cache or settings.FASTF1_CACHE)
    engine = make_engine(settings)
    try:
        async with make_sessionmaker(engine)() as session:
            if args.cmd == "demo":
                await load_demo(session)
            elif args.cmd == "schedule":
                await load_schedule(session, args.first, args.last or args.first)
            elif args.cmd == "race":
                race_id: int | str = int(args.race) if args.race.isdigit() else args.race
                ok = await fit_race(session, args.season, race_id, args.json_out, allow_wet=args.allow_wet)
                return 0 if ok else 1
            else:
                await fit_season(session, args.season)
    finally:
        await engine.dispose()
    return 0


def main(argv: list[str] | None = None) -> None:
    sys.exit(asyncio.run(run(parse_args(argv))))


if __name__ == "__main__":
    main()
