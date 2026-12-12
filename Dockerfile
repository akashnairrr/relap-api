FROM python:3.15-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1

WORKDIR /code

COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --group dev --no-cache
ENV PATH="/code/.venv/bin:$PATH"

COPY ./app ./app
COPY ./alembic ./alembic
COPY alembic.ini VERSION .coveragerc pyproject.toml ./

EXPOSE 8000
CMD ["sh", "-c", "alembic upgrade head && if [ \"$ENVIRONMENT\" = local ] || [ \"$ENVIRONMENT\" = dev ]; then exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload; else exec uvicorn app.main:app --host 0.0.0.0 --port 8000; fi"]
