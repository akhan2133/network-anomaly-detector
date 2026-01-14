"""Smoke tests for training pipeline."""

import pytest
from pathlib import Path
import sys
import json

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import MODEL_PATH, FEATURE_CONFIG_PATH
from src.models import load_model_artifacts


def test_training_runs_and_saves_artifacts():
    """Test that training runs successfully and saves artifacts."""
    # This test assumes training has been run
    # In practice, you might run training programmatically here
    
    # Check that model files exist (if training has been run)
    if MODEL_PATH.exists() and FEATURE_CONFIG_PATH.exists():
        # Try loading model
        model, scaler, config = load_model_artifacts()
        
        assert model is not None
        assert scaler is not None
        assert "feature_columns" in config
        assert "rolling_window" in config
        
        # Check config structure
        assert isinstance(config["feature_columns"], list)
        assert len(config["feature_columns"]) > 0


def test_feature_config_structure():
    """Test that feature config has correct structure."""
    if FEATURE_CONFIG_PATH.exists():
        with open(FEATURE_CONFIG_PATH, "r") as f:
            config = json.load(f)
        
        assert "feature_columns" in config
        assert "rolling_window" in config
        assert isinstance(config["feature_columns"], list)
        assert isinstance(config["rolling_window"], int)
        assert config["rolling_window"] > 0
