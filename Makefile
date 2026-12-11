PYTHON ?= uv run python

.PHONY: install run debug clean lint

install:
	uv sync

index:
	$(PYTHON) -m src index --max_chunk_size 2000

search:
	$(PYTHON) -m src search "$(QUERY)" --k $(K)

debug:
	$(PYTHON) -m src search "$(QUERY)" --k 5

clean:
	rm -rf data/processed/* data/output/*

lint:
	uv run flake8 src
	uv run mypy src --strict
