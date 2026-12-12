.PHONY: install run debug clean lint lint-strict api

ARGS ?=
FLAKE8_EXCLUDE = .venv,venv,data,.git,__pycache__,.mypy_cache
MYPY_EXCLUDE = (^|/)(\.venv|venv|data)/

install:
	uv sync

run:
	uv run python -m src $(ARGS)

debug:
	uv run python -m pdb -m src $(ARGS)

api:
	uv run uvicorn src.api.app:app --host 127.0.0.1 --port 8000

clean:
	find . -type d -name "__pycache__" -not -path "./.venv/*" -prune -exec rm -rf {} +
	rm -rf .mypy_cache .pytest_cache .ruff_cache

lint:
	uv run flake8 . --exclude $(FLAKE8_EXCLUDE)
	uv run mypy . --exclude '$(MYPY_EXCLUDE)' --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	uv run flake8 . --exclude $(FLAKE8_EXCLUDE)
	uv run mypy . --exclude '$(MYPY_EXCLUDE)' --strict