.PHONY: setup test build run load audit

PYTHON ?= python3.11
IMAGE ?= mlops-oip:local

setup:
	$(PYTHON) -m venv .venv
	.venv/bin/python -m pip install --require-hashes -r requirements.txt
	.venv/bin/python scripts/download_model.py

test:
	.venv/bin/python -m unittest discover -s tests -v

build:
	docker build --platform linux/amd64 -t $(IMAGE) .

run:
	docker run --rm --cpus=4 --memory=2g -p 127.0.0.1:8000:8000 $(IMAGE)

load:
	$(PYTHON) scripts/load_test.py --duration 30 --concurrency 8

audit:
	$(PYTHON) scripts/audit_image.py $(IMAGE)
