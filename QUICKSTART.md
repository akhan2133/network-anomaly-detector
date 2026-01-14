# Quick Start Guide

## Prerequisites

- Python 3.11+
- pip (Python package manager)

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Running the Project (Step by Step)

### Step 1: Generate Data

Generate synthetic network data with anomalies:

```bash
make data
# OR
python -m src.data_gen
```

**What to check:**
- File `data/raw/network_logs.csv` should be created
- File should have ~40,000+ rows (14 days × 3 regions × 288 points/day)
- Check file: `head -20 data/raw/network_logs.csv`
- Verify columns: timestamp, region, traffic_mbps, latency_ms, error_rate, packet_loss, active_users, anomaly_type, is_anomaly

### Step 2: Train Model

Train the anomaly detection model:

```bash
make train
# OR
python scripts/train.py
```

**What to check:**
- Training should complete without errors
- Model files created:
  - `models/isolation_forest.joblib`
  - `models/feature_config.json`
- Training metrics printed:
  - Precision, Recall, F1 Score, ROC-AUC
  - Metrics should be reasonable (F1 > 0.5 is good for anomaly detection)

### Step 3: Run API

Start the FastAPI service:

```bash
make api
# OR
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

**What to check:**
- API starts successfully (no errors)
- Visit `http://localhost:8000/docs` to see API documentation
- Test health endpoint: `curl http://localhost:8000/health`
  - Should return: `{"status":"ok","service":"network-anomaly-agent"}`

### Step 4: Test Detection

Test anomaly detection with a sample record:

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

**What to check:**
- Response should have `results` array
- Each result should have: `is_anomaly`, `score`, `anomaly_explanation`, `suggested_action`, `anomaly_type_guess`
- High latency/error values should trigger anomaly detection

### Step 5: Run Tests

Run the test suite:

```bash
make test
# OR
pytest tests/ -v
```

**What to check:**
- All tests should pass (or skip if model not trained)
- Tests cover: data generation, features, training, API

## Quick Verification Checklist

✅ **Data Generation:**
- [ ] `data/raw/network_logs.csv` exists
- [ ] File has correct schema (9 columns)
- [ ] Anomaly rate is ~1-2%
- [ ] Anomaly types include: none, latency_spike, traffic_drop_outage, error_burst

✅ **Model Training:**
- [ ] `models/isolation_forest.joblib` exists
- [ ] `models/feature_config.json` exists
- [ ] Training completes with metrics printed
- [ ] F1 score > 0.4 (anomaly detection is hard!)

✅ **API Service:**
- [ ] `/health` endpoint works
- [ ] `/detect` endpoint accepts requests
- [ ] Responses have correct schema
- [ ] Anomaly explanations are generated

✅ **Tests:**
- [ ] `pytest tests/` runs without errors
- [ ] Test data generation works
- [ ] Test features work
- [ ] Test API structure works

## Troubleshooting

**Problem: "ModuleNotFoundError"**
- Solution: Run `pip install -r requirements.txt`

**Problem: "FileNotFoundError: data/raw/network_logs.csv"**
- Solution: Run `make data` first

**Problem: "Model not loaded" error in API**
- Solution: Run `make train` first to create model files

**Problem: Tests fail with import errors**
- Solution: Make sure you're in the project root directory
- Try: `python -m pytest tests/ -v`

**Problem: API returns 503 on /detect**
- Solution: Train the model first: `make train`

## Expected Outputs

### Data Generation
```
Generating synthetic network data...
Generated 40320 records
Anomaly rate: 1.85%
Saved to data/raw/network_logs.csv
```

### Training
```
Training Anomaly Detection Model
============================================================
1. Loading data...
   Loaded 40320 records
2. Preprocessing...
3. Creating features...
   Created 25 features
4. Splitting data (time-aware, per region)...
   Train: 28224 records
   Test: 12096 records
5. Training model (contamination=0.018)...
6. Evaluating on test set...
============================================================
Test Set Metrics:
============================================================
  Precision:  0.XXXX
  Recall:     X.XXXX
  F1 Score:   X.XXXX
  ROC-AUC:    X.XXXX
============================================================
7. Saving model artifacts...
Model saved to models/isolation_forest.joblib
Feature config saved to models/feature_config.json
✓ Training complete!
```

### API Response Example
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
