PY ?= python

retrieval:
	$(PY) scripts/eval_retrieval.py

rerank:
	$(PY) scripts/train_reranker.py

plot:
	$(PY) scripts/plot.py

answers:
	$(PY) scripts/eval_answers.py --n 300

test:
	$(PY) -m pytest -q tests

all: retrieval rerank plot
