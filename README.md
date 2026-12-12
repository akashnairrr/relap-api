# F1 strategy what-if simulator (private, v1 in progress)

Pick a past race (2018 onward), change one driver's tyre strategy, and see how the race would have gone, lap by lap, next to what really happened.

- `backend/strategysim/` is the simulator engine: plain Python, no web framework.
- `backend/app/` is the FastAPI API (coming next).
- `frontend/` is the Next.js site (coming next).

Races before 2018 are left out: lap-by-lap tyre data only exists from 2018.

## Run the tests

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```
