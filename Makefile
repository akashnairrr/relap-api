# ReLap API: entry point for people and CI. Run `make help` for the list.

COMPOSE := $(shell docker compose version >/dev/null 2>&1 && echo "docker compose" || echo "docker-compose")
TEST_COMPOSE := COMPOSE_FILE=docker-compose.yaml:docker-compose.test.yaml $(COMPOSE) -p relap-test
PORT ?= 8000
PYTEST_ARGS := --cov=app --cov-report=term-missing --cov-report=html:test-results/coverage --cov-report=xml:test-results/coverage.xml --junitxml=test-results/junit.xml --html=test-results/report.html --self-contained-html

.PHONY: help install env db dev migrate demo test_local test lint format typecheck check

help:
	@grep -E "^[a-z_]+:.*## " $(MAKEFILE_LIST) | sed "s/:.*## /\t/"

install: ## Install dependencies (all groups) from the lockfile
	uv sync --locked --all-groups

env: ## Create .env.dev from .env.example if it is missing
	@test -f .env.dev || cp .env.example .env.dev

db: env ## Start Postgres in Docker and wait until it is ready
	$(COMPOSE) up db -d --wait

migrate: ## Apply database migrations
	uv run alembic upgrade head

dev: db migrate ## Run the API on your machine with reload
	uv run uvicorn app.main:app --reload --port $(PORT)

demo: ## Load the made-up demo race
	uv run python -m app.scripts.precompute demo

test_local: db ## Run the tests on your machine against the Docker Postgres
	@$(COMPOSE) exec -T db psql -U sim -d relap -tc "SELECT 1 FROM pg_database WHERE datname = 'relap_test'" | grep -q 1 || $(COMPOSE) exec -T db createdb -U sim relap_test
	DATABASE_URL=postgresql+asyncpg://sim:sim@localhost:5432/relap_test uv run pytest $(PYTEST_ARGS)

test: ## Run the tests in Docker, the way CI does
	mkdir -p test-results
	$(TEST_COMPOSE) up -d --wait db
	$(TEST_COMPOSE) run --build --rm api pytest $(PYTEST_ARGS); status=$$?; $(TEST_COMPOSE) down -v; exit $$status

lint: ## Check lint and formatting
	uv run ruff check .
	uv run ruff format --check .

format: ## Fix lint and formatting
	uv run ruff check --fix .
	uv run ruff format .

typecheck: ## Strict type check
	uv run --group lint mypy --config-file mypy.ini

check: lint typecheck test_local ## Everything CI checks, on your machine
