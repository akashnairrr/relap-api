# ReLap API: notes for coding agents

FastAPI + Postgres backend for ReLap, an F1 tyre and pit strategy what-if simulator. Python 3.12, uv.

## Commands

- `make install`: install from `uv.lock` (always `uv sync --locked`, never `--frozen`)
- `make dev`: Postgres in Docker, migrations, API with reload on :8000
- `make lint`, `make format`, `make typecheck`
- `make test_local` (host, Docker Postgres) or `make test` (all in Docker, as CI runs it)
- `uv run alembic revision --autogenerate -m "..."`: new migration after a model change

## Layers

- **routers/**: HTTP only. Delegate at once to an action. No try/except, no queries.
- **actions/**: one function per use case, reads included. Raise `DomainError`, never `HTTPException`.
- **services/**: domain logic and data access. `services/simulator/` is the engine (plain Python, no web or DB imports). `services/race_store.py` holds every query. `services/fastf1_loader.py` is the only module that imports FastF1.
- **models/**: `*_models.py` are SQLAlchemy tables; `*_crud_models.py` are request and response schemas.
- **errors/**: `ErrorCode` enum and the handlers that turn errors into `{detail, code, params, request_id}`.
- **scripts/precompute.py**: the data job. The API never calls FastF1.
- **services/refit.py**: refits stored races from their stored lap data when `ENGINE_VERSION` changes; runs in the background on API start.

## Rules

- Settings only through `get_settings()`; secrets are `SecretStr`.
- loguru for logging, no `print` outside `app/scripts`.
- No `# noqa` or `# type: ignore` to get green: fix the code. mypy runs in strict mode.
- Every schema change gets an Alembic migration.
- Bump `ENGINE_VERSION` when the engine's output changes (stored races are refitted on start), and `LOADER_VERSION` when the FastF1 conversion changes (races must be reloaded with `precompute season`).
- Tests hit a real Postgres, not mocks.
- With no strategy change, a simulation must return the real race exactly (`test_unchanged_run_is_the_real_race`).
- Tests use made-up races with known numbers (`app/tests/synthetic.py`); there's no demo race in the app.
