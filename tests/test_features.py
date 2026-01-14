"""Tests for feature engineering."""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.features import create_features, get_feature_columns


@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    timestamps = pd.date_range("2025-01-01", periods=50, freq="5min")
    data = []
    for region in ["NA", "EU"]:
        for i, ts in enumerate(timestamps):
            data.append({
                "timestamp": ts,
                "region": region,
                "traffic_mbps": 1000 + i * 10 + np.random.randn(),
                "latency_ms": 20 + np.random.randn(),
                "error_rate": 0.001 + np.random.exponential(0.0001),
                "packet_loss": 0.0001 + np.random.exponential(0.00005),
                "active_users": 100 + i * 2 + np.random.randn(),
            })
    df = pd.DataFrame(data)
    df["anomaly_type"] = "none"
    df["is_anomaly"] = 0
    return df


def test_feature_creation(sample_data):
    """Test that features are created correctly."""
    feature_df = create_features(sample_data, rolling_window=12, include_target=True)
    
    # Should have feature columns
    feature_cols = get_feature_columns()
    for col in feature_cols:
        assert col in feature_df.columns, f"Missing feature column: {col}"
    
    # Should not have NaNs after warmup
    assert not feature_df[feature_cols].isna().any().any(), "Features should not have NaNs"
    
    # Check that rolling features exist
    assert "traffic_mbps_rolling_mean" in feature_df.columns
    assert "latency_ms_delta" in feature_df.columns
    assert "error_rate_zscore" in feature_df.columns
    
    # Check target is included
    assert "is_anomaly" in feature_df.columns


def test_feature_columns_no_target(sample_data):
    """Test feature creation without target."""
    feature_df = create_features(sample_data, include_target=False)
    assert "is_anomaly" not in feature_df.columns
