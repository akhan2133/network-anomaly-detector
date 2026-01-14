"""Tests for data generation."""

import pytest
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_gen import generate_data, GenConfig
from src.config import RAW_DATA_PATH


def test_data_generation():
    """Test that data generation works and produces correct schema."""
    config = GenConfig(days=1, anomalies_per_region=2, seed=42)
    df = generate_data(config)
    
    # Check schema
    expected_columns = [
        "timestamp", "region", "traffic_mbps", "latency_ms", "error_rate",
        "packet_loss", "active_users", "anomaly_type", "is_anomaly"
    ]
    assert list(df.columns) == expected_columns
    
    # Check data types
    assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])
    assert df["region"].dtype == "object"
    assert df["is_anomaly"].dtype in ["int64", "int32"]
    
    # Check regions
    assert set(df["region"].unique()) == {"NA", "EU", "APAC"}
    
    # Check anomaly types
    valid_anomaly_types = {"none", "latency_spike", "traffic_drop_outage", "error_burst"}
    assert set(df["anomaly_type"].unique()).issubset(valid_anomaly_types)
    
    # Check anomaly rate is nonzero
    anomaly_rate = df["is_anomaly"].mean()
    assert anomaly_rate > 0, "Should have some anomalies"
    assert anomaly_rate < 0.1, "Anomaly rate should be reasonable (< 10%)"
    
    # Check value ranges
    assert (df["traffic_mbps"] > 0).all()
    assert (df["latency_ms"] > 0).all()
    assert (df["error_rate"] >= 0).all()
    assert (df["packet_loss"] >= 0).all()
    assert (df["active_users"] >= 0).all()


def test_data_file_exists_if_generated():
    """Test that data file exists if generated."""
    # Generate data
    from src.data_gen import main as generate_main
    generate_main()
    
    # Check file exists
    assert RAW_DATA_PATH.exists(), f"Data file should exist at {RAW_DATA_PATH}"
    
    # Load and verify
    df = pd.read_csv(RAW_DATA_PATH)
    assert len(df) > 0, "Data file should not be empty"
    assert "is_anomaly" in df.columns
