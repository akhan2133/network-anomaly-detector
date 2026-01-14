# Network Anomaly Detector

An end-to-end machine learning system for detecting anomalies in telecom-style network time-series data. This project demonstrates practical ML engineering with MLOps best practices: synthetic data generation, feature engineering, model training, API serving, and agent-style explanations.

## Overview

The Network Anomaly Agent monitors network metrics (traffic, latency, error rates, etc.) across multiple regions and detects anomalous behavior. When anomalies are detected, the system provides:

- **Anomaly Detection**: Unsupervised learning using IsolationForest
- **Explanation**: Human-readable explanations of what's abnormal
- **Action Suggestions**: Recommended actions (monitor, notify oncall, open incident, etc.)
- **Anomaly Type Classification**: Heuristic classification of anomaly types

## Architecture

```
┌─────────────────┐
│  Data Generator │  -> data/raw/network_logs.csv
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Preprocessing  │  -> Feature Engineering
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Model Training │  -> models/isolation_forest.joblib
└────────┬────────┘         models/feature_config.json
         │
         ▼
┌─────────────────┐
│  FastAPI Service│  -> POST /detect
└────────┬────────┘     GET /health
         │
         ▼
┌─────────────────┐
│  Detection      │  -> Anomaly scores + explanations
└─────────────────┘     Action suggestions
```

## Quick Start

### 1. Generate Data

Generate 14 days of synthetic network data with injected anomalies:

```bash
make data
# or
python -m src.data_gen
```

This creates `data/raw/network_logs.csv` with the following schema:
- `timestamp`: DateTime (5-minute intervals)
- `region`: NA, EU, or APAC
- `traffic_mbps`: Network traffic in Mbps
- `latency_ms`: Round-trip latency in milliseconds
- `error_rate`: Fraction of failed packets
- `packet_loss`: Fraction of lost packets
- `active_users`: Number of active users
- `anomaly_type`: none, latency_spike, traffic_drop_outage, or error_burst
- `is_anomaly`: Binary label (0 or 1)

### 2. Train Model

Train the IsolationForest anomaly detection model:

```bash
make train
# or
python scripts/train.py
```

This will:
- Load and preprocess the data
- Create features (raw metrics + rolling statistics)
- Split data by time (70% train, 30% test) per region
- Train IsolationForest with feature scaling
- Evaluate on test set (precision, recall, F1, ROC-AUC)
- Save model artifacts to `models/`

### 3. Run API

Start the FastAPI service:

```bash
make api
# or
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at `http://localhost:8000`

### 4. Test Detection

Send a detection request:

```bash
curl -X POST "http://localhost:8000/detect" \
  -H "Content-Type: application/json" \
  -d '{
    "records": [
      {
        "timestamp": "2025-01-15T10:00:00",
        "region": "NA",
        "traffic_mbps": 1500.0,
        "latency_ms": 150.0,
        "error_rate": 0.05,
        "packet_loss": 0.02,
        "active_users": 150.0
      }
    ]
  }'
```

Example response:

```json
{
  "results": [
    {
      "is_anomaly": 1,
      "score": -0.623,
      "anomaly_explanation": "latency_ms is elevated (z-score: 4.23). 2 other metrics also abnormal.",
      "suggested_action": "notify_oncall",
      "anomaly_type_guess": "latency_spike"
    }
  ]
}
```

## Data Generation

The synthetic data generator creates realistic network behavior:

- **Daily Cycles**: Traffic and users follow sinusoidal daily patterns
- **Correlations**: Latency increases with traffic; error rates correlate with latency
- **Region Variations**: Different baseline metrics per region (NA, EU, APAC)

### Anomaly Types

Anomalies are injected as **window-based events** (30-90 minute windows):

1. **latency_spike**: 
   - Latency 3-7x normal
   - Error rate 2-5x normal
   - Packet loss 1.5-3x normal
   - Example: Network congestion or routing issues

2. **traffic_drop_outage**:
   - Traffic 2-15% of normal
   - Active users 5-20% of normal
   - Latency 0.6-1.4x normal
   - Example: Partial or full network outage

3. **error_burst**:
   - Error rate 8-15x normal
   - Packet loss 3-8x normal
   - Latency 1.2-2.5x normal
   - Example: Network instability without total failure

Anomalies occur at a rate of ~1-2% of total data points.

## Feature Engineering

Features include:

- **Raw Metrics**: traffic_mbps, latency_ms, error_rate, packet_loss, active_users
- **Rolling Statistics**: Mean and std over 1-hour windows (12 * 5min) per region
- **Delta Features**: Current value - rolling mean
- **Z-scores**: Standardized deviations from rolling mean

All features are computed per region to account for regional differences.

## Model Training

The model uses **IsolationForest** (unsupervised):

- Automatically estimates contamination rate from training data
- Uses StandardScaler for feature normalization
- Time-aware split: first 70% chronologically per region for training
- Evaluation metrics: Precision, Recall, F1, ROC-AUC

## API Endpoints

### GET /health

Health check endpoint.

**Response:**
```json
{
  "status": "ok",
  "service": "network-anomaly-agent"
}
```

### POST /detect

Detect anomalies in network records.

**Request Body:**
```json
{
  "records": [
    {
      "timestamp": "2025-01-15T10:00:00",
      "region": "NA",
      "traffic_mbps": 1000.0,
      "latency_ms": 25.0,
      "error_rate": 0.001,
      "packet_loss": 0.0001,
      "active_users": 100.0
    }
  ]
}
```

**Response:**
```json
{
  "results": [
    {
      "is_anomaly": 0,
      "score": 0.123,
      "anomaly_explanation": "No significant anomalies detected.",
      "suggested_action": "no_action",
      "anomaly_type_guess": "none"
    }
  ]
}
```

## Agent-Style Explanations

The system provides **explainable AI** without using LLMs:

- **Explanation**: Analyzes z-scores of features and identifies which metrics are abnormal
- **Suggested Action**: One of:
  - `no_action`: Normal operation
  - `monitor`: Mild anomaly, watch closely
  - `notify_oncall`: Significant anomaly, alert operations
  - `open_incident`: Critical issue, create incident ticket
- **Anomaly Type Guess**: Heuristic classification based on which metrics are abnormal:
  - High latency → `latency_spike`
  - Low traffic + low users -> `traffic_drop_outage`
  - High error rate/packet loss -> `error_burst`

## Testing

Run tests:

```bash
make test
# or
pytest tests/ -v
```

Tests cover:
- Data generation (schema, anomaly rates, valid values)
- Feature engineering (rolling features, no NaNs)
- Training pipeline (model artifacts saved correctly)
- API endpoints (health, detect structure)

## Docker

Build and run with Docker:

```bash
# Build image
docker build -t network-anomaly-agent .

# Run container (requires models/ directory with trained model)
docker run -p 8000:8000 network-anomaly-agent
```

**Note**: Models must be trained before running in Docker. Either:
1. Train locally and copy `models/` into the image, or
2. Train inside the container, or
3. Use a multi-stage build or volume mount for models

## Project Structure

```
network-anomaly-agent/
├── src/
│   ├── config.py          # Configuration constants
│   ├── data_gen.py        # Synthetic data generation
│   ├── data_loader.py     # Data loading utilities
│   ├── preprocess.py      # Preprocessing functions
│   ├── features.py        # Feature engineering
│   ├── models.py          # Model training and loading
│   ├── detection.py       # Inference and explanations
│   └── api.py             # FastAPI service
├── scripts/
│   └── train.py           # Training CLI
├── tests/
│   ├── test_data_gen.py
│   ├── test_features.py
│   ├── test_train_smoke.py
│   └── test_api.py
├── data/
│   ├── raw/               # Generated CSV data
│   └── processed/         # Processed data (if needed)
├── models/                # Trained model artifacts
├── requirements.txt       # Python dependencies
├── Dockerfile             # Docker configuration
├── Makefile               # Convenience commands
└── README.md              # This file
```

## Tech Highlights

- **Production-Ready ML Pipeline**: End-to-end workflow from data generation to API serving
- **Time-Aware Splitting**: Prevents data leakage with chronological train/test splits per region
- **Feature Engineering**: Rolling statistics and z-scores capture temporal patterns
- **Explainable AI**: Rule-based explanations and action suggestions without LLM dependencies
- **FastAPI Integration**: Modern async API with Pydantic validation
- **Reproducibility**: Random seeds, deterministic preprocessing, versioned artifacts
- **MLOps Best Practices**: Separation of training/inference, model versioning, clean code structure
- **Comprehensive Testing**: Unit tests for data generation, features, training, and API

## Requirements

- Python 3.11+
- Dependencies: pandas, numpy, scikit-learn, fastapi, uvicorn, joblib, pydantic, pytest

## License
This project is licensed under the [MIT License](LICENSE)
