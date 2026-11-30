PYTHON ?= .venv/bin/python
.PHONY: serve train test notebook
serve:
	$(PYTHON) -m uvicorn bankflow.api:app --host 127.0.0.1 --port 8000
train:
	$(PYTHON) -m scripts.train --trials 18
test:
	$(PYTHON) -m pytest -q
notebook:
	$(PYTHON) -m scripts.build_notebook
