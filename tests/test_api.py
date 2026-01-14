"""Tests for FastAPI endpoints."""

import pytest
from fastapi.testclient import TestClient
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.api import app
from src.config import MODEL_PATH, FEATURE_CONFIG_PATH


@pytest.fixture
def client():
    """Create test client."""
    return TestClient(app)


def test_health_endpoint(client):
    """Test /health endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "service" in data


def test_detect_endpoint_structure(client):
    """Test /detect endpoint structure (may fail if model not trained)."""
    sample_records = [
        {
            "timestamp": "2025-01-01T10:00:00",
            "region": "NA",
            "traffic_mbps": 1000.0,
            "latency_ms": 25.0,
            "error_rate": 0.001,
            "packet_loss": 0.0001,
            "active_users": 100.0
        }
    ]
    
    response = client.post("/detect", json={"records": sample_records})
    
    if response.status_code == 503:
        # Model not trained - that's okay for structure test
        pytest.skip("Model not trained - skipping detection test")
    
    assert response.status_code == 200
    data = response.json()
    
    # Check response structure
    assert "results" in data
    assert isinstance(data["results"], list)
    assert len(data["results"]) == len(sample_records)
    
    # Check result structure
    result = data["results"][0]
    assert "is_anomaly" in result
    assert "score" in result
    assert "anomaly_explanation" in result
    assert "suggested_action" in result
    assert "anomaly_type_guess" in result
    
    # Check types
    assert isinstance(result["is_anomaly"], int)
    assert isinstance(result["score"], (int, float))
    assert isinstance(result["anomaly_explanation"], str)
    assert isinstance(result["suggested_action"], str)
    assert isinstance(result["anomaly_type_guess"], str)


def test_detect_multiple_records(client):
    """Test /detect with multiple records."""
    if not MODEL_PATH.exists():
        pytest.skip("Model not trained")
    
    sample_records = [
        {
            "timestamp": "2025-01-01T10:00:00",
            "region": "NA",
            "traffic_mbps": 1000.0,
            "latency_ms": 25.0,
            "error_rate": 0.001,
            "packet_loss": 0.0001,
            "active_users": 100.0
        },
        {
            "timestamp": "2025-01-01T10:05:00",
            "region": "EU",
            "traffic_mbps": 800.0,
            "latency_ms": 30.0,
            "error_rate": 0.002,
            "packet_loss": 0.0002,
            "active_users": 80.0
        }
    ]
    
    response = client.post("/detect", json={"records": sample_records})
    
    if response.status_code == 503:
        pytest.skip("Model not trained")
    
    assert response.status_code == 200
    data = response.json()
    assert len(data["results"]) == 2
