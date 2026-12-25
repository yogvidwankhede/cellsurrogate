PY ?= python

setup:
	$(PY) -m pip install -r requirements.txt ruff

test:
	ruff check .
	$(PY) -m unittest discover -s tests -t . -v

smoke:
	PY="$(PY)" scripts/run_all.sh configs/smoke.json

reproduce:
	PY="$(PY)" scripts/run_all.sh

.PHONY: setup test smoke reproduce
