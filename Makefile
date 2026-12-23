PY ?= .venv/bin/python
IMAGE ?= learnova

.PHONY: install install-ml test lint format run docker-build docker-build-ml up down ollama-pull landmarker

install:
	uv venv -p 3.12 .venv && uv pip install --python $(PY) -r requirements-dev.txt

# Optional extras: MediaPipe landmarks + CPU PyTorch for the C3D model
install-ml: landmarker
	uv pip install --python $(PY) torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
	uv pip install --python $(PY) -r requirements-ml.txt

landmarker:
	mkdir -p deep_learning/models
	curl -fL -o deep_learning/models/face_landmarker.task \
	  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task

test:
	$(PY) -m pytest --cov=lms --cov=deep_learning

lint:
	$(PY) -m ruff check . && $(PY) -m ruff format --check .

format:
	$(PY) -m ruff format . && $(PY) -m ruff check --fix .

run:
	SESSION_COOKIE_SECURE=false $(PY) app.py

docker-build:
	docker build -t $(IMAGE) .

docker-build-ml:
	docker build -t $(IMAGE):ml --build-arg WITH_ML=1 .

up:
	docker compose up --build -d

down:
	docker compose down

ollama-pull:
	docker compose exec ollama ollama pull bge-m3
	docker compose exec ollama ollama pull llama3.2
