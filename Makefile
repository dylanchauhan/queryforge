PYTHON ?= python3
VENV := .venv/bin/python
SPIDER ?= data/spider

.PHONY: setup test synthetic spider
setup:
	$(PYTHON) -m venv .venv
	$(VENV) -m pip install -e '.[test]'
test:
	$(VENV) -m pytest -q
synthetic:
	$(VENV) -m queryforge.prepare synthetic
spider:
	$(VENV) -m queryforge.prepare spider --root "$(SPIDER)"
