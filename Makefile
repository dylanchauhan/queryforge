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

MODEL ?= $(HOME)/Downloads/Qwen2.5-Coder-0.5B-Instruct-f16.gguf
OUT ?= runs/base-$(shell date +%Y%m%d-%H%M%S)
.PHONY: validate smoke baseline timing sft combined pilot grpo
validate:
	$(VENV) -m queryforge.validate
smoke:
	$(VENV) -m queryforge.evaluate --model "$(MODEL)" --out "$(OUT)" --smoke
baseline:
	$(VENV) -m queryforge.evaluate --model "$(MODEL)" --out "$(OUT)"
timing sft combined pilot grpo:
	bash cloud/launch.sh $@
