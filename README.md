# ReLap API (private)

Pick a past race (2018 onward), change one driver's tyre strategy, and see how the race would have gone, lap by lap, next to what really happened. This repo is the Python side: the simulator engine, the FastAPI API and the FastF1 data job. The Next.js site is in `relap-web`.

Races before 2018 are left out: lap-by-lap tyre data only exists from 2018.

## What's where

```
app/
  main.py            builds the app: logging, errors, CORS, request ids, routers
  config/config.py   Settings (from the environment or .env.dev) and get_settings()
  routers/           HTTP only: health, seasons, races
  actions/           one function per use case
  services/
    simulator/       the engine: fit.py, engine.py, quality.py, summary.py
    race_store.py    every database query
    fastf1_loader.py the only module that imports FastF1
  models/            SQLAlchemy tables and API schemas
  errors/            error codes and handlers
  lib/               lifespan, database engine, logging
  scripts/precompute.py  the data job
  tests/            tests, and synthetic.py: made-up races with known numbers
alembic/             database migrations
```

## Run it on your computer

You need [uv](https://docs.astral.sh/uv/) and Docker Desktop. On Windows, run the `make` targets' commands by hand if you don't have `make`; they're in the Makefile.

```bash
make install          # uv sync --locked --all-groups
make env              # creates .env.dev from .env.example
make db               # Postgres in Docker
make migrate          # uv run alembic upgrade head
make dev              # API on http://localhost:8000 (docs at /docs)
```

Or run Postgres and the API together in Docker: `docker compose up --build`.

### Load real races (needs internet)

One command per race. The race can be a round number or a name:

```bash
uv run python -m app.scripts.precompute race 2021 Spain
uv run python -m app.scripts.precompute race 2023 4
```

Or a whole season. It skips races that haven't happened yet and races that are already up to date; `--force` loads them all again:

```bash
uv run python -m app.scripts.precompute season 2021
```

When the engine changes (`ENGINE_VERSION` in `services/race_store.py`), the API refits older races on start from the lap data it already stored, in the background, with no download (`REFIT_ON_START=false` turns that off). `precompute refit` does the same by hand. When the loader changes (`LOADER_VERSION` in `services/simulator/model.py`), the races have to come from FastF1 again: rerun `precompute season` for each season.

Drivers who are in the official result but have no laps in the timing data (usually they didn't start) are listed in the race with `can_change: false`.

A stint the timing data has no compound for gets one guessed from its lap times: the fitted compound whose model sits closest to its clean laps. Its stint comes back with `estimated: true`, and the guess is left out of the fit. A driver whose lap times put them 5 or more places from their official finish gets a `timing_note`, because their timing data looks wrong.

The first load of a race takes a minute or two while FastF1 downloads it; after that it's cached in `.fastf1-cache/`. Each run prints a fit report: tyre wear per compound, pit loss, whether the no-change run matches the real race, and how close the model gets on its own.

## Live site

The API runs on Render's free plan (Frankfurt), the database on Neon, and the site on Vercel.

- **Deploys:** `render.yaml` describes the service. Render builds the Dockerfile from `main` after CI passes, without the test tools (`INSTALL_DEV=false` reaches the build as a build arg).
- **First-time setup:** in Render, choose New, then Blueprint, pick this repository, and paste the database address when it asks for `DATABASE_URL`.
- **Sleeping:** a free service sleeps after 15 minutes without visits, and the next visit waits about a minute while it starts.
- **Database address:** use Neon's direct address, not the `-pooler` one, in the form `postgresql+asyncpg://USER:PASSWORD@HOST/DB?ssl=require` (Neon shows `postgresql://...?sslmode=require&channel_binding=require`; change the start and the end).
- **New races:** the live API never calls FastF1. After a race weekend, load it from your computer straight into the live database: `DATABASE_URL='<Neon address>' uv run python -m app.scripts.precompute season 2026`.
- **Engine changes:** the free plan has a tenth of a CPU, so `REFIT_ON_START` is off there. After deploying an `ENGINE_VERSION` bump, run `DATABASE_URL='<Neon address>' uv run python -m app.scripts.precompute refit` from your computer.

## API

- `GET /api/health`
- `GET /api/seasons`
- `GET /api/races?season=2021`
- `GET /api/races/{season}/{round}`: drivers, real strategies, fitted numbers, quality checks
- `POST /api/races/{season}/{round}/simulate` with `{"driver": "HAM", "stints": [{"compound": "MEDIUM", "start_lap": 1, "end_lap": 20}, {"compound": "HARD", "start_lap": 21, "end_lap": 66}]}`

Errors always come back as `{"detail", "code", "params", "request_id"}`.

Simulations are limited, because they're the one CPU-heavy call and the free plan has a tenth of a CPU. Each visitor gets `SIMULATE_PER_MINUTE` (30) a minute; past that they get a 429 with `Retry-After`. Browsers reach the API only through the site, so the site names the visitor: it sends `X-Relap-Client-IP` with `X-Relap-Proxy-Secret`, and the API trusts that address only when the secret matches `PROXY_SECRET` (the site's `API_PROXY_SECRET`, the same value). Any other caller is counted by its connection address, which behind Render's load balancer puts every direct caller in one shared limit. At most `SIMULATE_CONCURRENCY` (2) run at once, off the event loop; a request that can't get a slot within `SIMULATE_WAIT` (2) seconds gets a 503. Request fields have size caps (driver code up to 8 characters, compound up to 16, laps up to 200, at most 6 stints).

## Checks

```bash
make lint             # ruff check + ruff format --check
make typecheck        # mypy, strict
make test_local       # pytest against the Docker Postgres
make test             # everything in Docker, as CI runs it
```

CI (`.github/workflows/ci.yml`) runs lint, types and tests on pull requests and pushes to `dev` and `main`. The `ci` job is the one to require in branch rules.

## How the simulation works (v1)

Each lap time is `base pace + fuel term + compound offset + wear x tyre age + drop-off + dirty air`, fitted per race on clean laps (no lap 1, pit laps, or safety car laps). Teams pit before a tyre falls away, so each dry compound gets a usual life for the race: the oldest any car ran it, or its share of the medium's life (soft 0.6, hard 1.4), whichever is longer. Past that life the drop-off adds `0.02 x (laps over)^2` a lap, at most 5 s, so no real lap has any. Dirty air is what a lap started within 1 s of the car ahead costs, fading out by 2.5 s. For a what-if, the edited driver's lap is their real lap plus the model's difference between the new and real tyres and stops, so with no change it's exactly the real race. Real-race effects the model doesn't know about stay in. Every car races the cars around it: a pass the real race didn't have needs a pace advantage above the track's overtaking threshold, a pass the real race had still needs the pace it had then, and a car that can't pass sits just behind. A car closer behind another than it really was loses the dirty-air cost, and one now in clean air gains it back. There's no new passing under a VSC. Under a safety car the whole field queues: nobody passes anyone except through the pits, and a car whose race changed takes the queue slot of its place, moving the cars behind it down (they keep that loss after the restart). A stop under a safety car costs the share of a normal stop measured in that race; a new stop on the same laps as cars that really stopped then drives their pit laps, so cars that stop together keep their order.

Rivals react, on by default (`rivals_react` in the simulate request): when the edited driver makes a new stop, up to 5 cars near them can change a stop to answer it, stopping under the same safety car or covering an undercut on the next lap. A rival does this only when it wins back a place the change took from it, and the whole race is run again with it, so there's one result. Safety cars, VSCs and red flags stay where race control really called them.

Every compound of the race can be picked. From 2019 that's always soft, medium and hard; a compound nobody ran gets its pace and wear estimated from the compounds either side of it, and the result says so.

Wet and mixed races are in. When wet-weather tyres were run, each lap gets its own pace for slicks and for wet-weather tyres, measured from the cars that ran each. A swap between the two is priced from that gap, and refused on laps where the field didn't run both.

Not yet: rivals changing more than one stop, team orders, safety car edits (v2), crashes and red flags (v3).
