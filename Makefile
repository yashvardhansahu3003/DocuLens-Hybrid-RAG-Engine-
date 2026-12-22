.PHONY: install pdf benchmark visuals docs api ui test lint

PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest
RUFF := .venv/bin/ruff

install:
	python3 -m venv .venv
	.venv/bin/python -m pip install --upgrade pip setuptools
	.venv/bin/pip install -e ".[dev]"

pdf:
	$(PYTHON) scripts/generate_sample_pdf.py

benchmark:
	$(PYTHON) scripts/run_benchmark.py

visuals:
	$(PYTHON) scripts/export_visuals.py

docs:
	$(PYTHON) scripts/export_docs.py

api:
	PYTHONPATH=src .venv/bin/uvicorn doculens.api.main:app --host 0.0.0.0 --port 8000 --reload

ui:
	.venv/bin/streamlit run ui/app.py --server.port 8501

test:
	$(PYTEST) -v

lint:
	$(RUFF) check src tests scripts ui
