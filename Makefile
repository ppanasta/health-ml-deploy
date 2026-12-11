.PHONY: install test lint train serve docker-build docker-run predict k8s-up k8s-status k8s-predict k8s-down

install:
	pip install -r requirements-dev.txt

lint:
	ruff check . && ruff format --check .

test:
	pytest

train:
	PYTHONPATH=src python -m ml_service.train --output-dir models

serve: train
	MODEL_DIR=models uvicorn ml_service.api:app --app-dir src --port 8000 --reload

docker-build: train
	docker build -t ml-service:local .

docker-run: docker-build
	docker run --rm -p 8000:8000 ml-service:local

predict:
	curl -s -X POST localhost:8000/v1/predict -H 'content-type: application/json' \
	  -d @scripts/sample_request.json | python -m json.tool

k8s-up:
	python scripts/local_k8s.py up

k8s-status:
	python scripts/local_k8s.py status

k8s-predict:
	python scripts/local_k8s.py predict

k8s-down:
	python scripts/local_k8s.py down
