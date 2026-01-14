.PHONY: data train api test clean help

help:
	@echo "Available targets:"
	@echo "  make data    - Generate synthetic network data"
	@echo "  make train   - Train anomaly detection model"
	@echo "  make api     - Run FastAPI service locally"
	@echo "  make test    - Run pytest tests"
	@echo "  make clean   - Clean generated files (data, models)"

data:
	@echo "Generating synthetic network data..."
	python -m src.data_gen

train:
	@echo "Training anomaly detection model..."
	python scripts/train.py

api:
	@echo "Starting FastAPI service..."
	uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload

test:
	@echo "Running tests..."
	pytest tests/ -v

clean:
	@echo "Cleaning generated files..."
	rm -rf data/raw/*.csv
	rm -rf models/*.joblib
	rm -rf models/*.json
	rm -rf data/processed/*
	rm -rf __pycache__ */__pycache__ */*/__pycache__
	rm -rf .pytest_cache
	rm -rf *.egg-info
