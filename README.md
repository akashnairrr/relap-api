# Strategy what-if simulator: backend (private)

Pick a past race (2018 onward), change one driver's tyre strategy, and see how the race would have gone, lap by lap, next to what really happened. This repo is the Python side: the simulator engine, the FastAPI API and the FastF1 data job. The Next.js site is in `f1-strategy-simulator-web`.

Races before 2018 are left out: lap-by-lap tyre data only exists from 2018.

## What's where

- `strategysim/`: the simulator engine. Plain Python with no web framework, so the API, the data job and the tests all use the same code.
  - `fit.py` fits one race's lap-time model: driver pace, fuel, and wear and pace per compound, from clean green-flag laps, plus pit loss.
  - `engine.py` runs a what-if: one driver's new stints, everyone else replays their real race. With no change it returns the real race exactly.
  - `quality.py` checks each fitted race: the no-change run, and how close the model gets on its own.
  - `summary.py` writes the plain-language summary and the confidence note.
  - `synthetic.py` is a made-up demo race used by the tests and for working on the site.
- `jobs/`: the data step. `fastf1_loader.py` is the only code that imports FastF1.
- `app/`: the FastAPI app and the Postgres schema. The API never calls FastF1; it loads the stored model.

## Run it on your computer

You need Python 3.11 or newer, and Docker Desktop for Postgres (or any Postgres 14+).

```bash
docker compose up -d                      # Postgres on localhost:5432
python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                      # Windows: copy .env.example .env

python -m jobs.cli init-db                # create the tables
python -m jobs.cli demo                   # optional: the made-up demo race
```

### Load real races (needs internet)

One command per race. The race can be a round number or a name:

```bash
python -m jobs.cli race 2021 Spain
python -m jobs.cli race 2023 4
```

Or a whole season (skips races that haven't happened yet, and wet races, which v1 doesn't cover):

```bash
python -m jobs.cli season 2021
```

The first load of a race takes a minute or two while FastF1 downloads it; after that it's cached in `.fastf1-cache/`. Each run prints a fit report: tyre wear per compound, pit loss, whether the no-change run matches the real race, and how close the model gets on its own.

### Start the API

```bash
uvicorn app.main:app --reload --port 8000
```

Settings come from `.env` (database address, whether to show the demo race).

Endpoints:

- `GET /api/seasons`
- `GET /api/races?season=2021`
- `GET /api/races/{season}/{round}`: drivers, real strategies, fitted numbers, quality checks
- `POST /api/races/{season}/{round}/simulate` with `{"driver": "HAM", "stints": [{"compound": "MEDIUM", "start_lap": 1, "end_lap": 20}, {"compound": "HARD", "start_lap": 21, "end_lap": 66}]}`

### Tests

```bash
pytest -q
```

## How the simulation works (v1)

Each lap time is `base pace + fuel term + compound offset + wear x tyre age`, fitted per race on clean laps (no lap 1, pit laps, or safety car laps). For a what-if, the edited driver's lap is their real lap plus the model's difference between the new and real tyres and stops, so with no change it's exactly the real race. Real-race effects the model doesn't know about stay in. A pass the real race didn't have needs a pace advantage above the track's overtaking threshold. There's no passing under a safety car or VSC, and the queue closes up behind a safety car. A stop under a safety car costs the share of a normal stop measured in that race.

Not in v1: safety car edits (v2), crashes and red flags (v3), rivals reacting (v2 or v3), wet races.
