"""Model training for anomaly detection."""

import json
from pathlib import Path
from typing import Dict, Any
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib

from .config import MODEL_PATH, FEATURE_CONFIG_PATH, RANDOM_SEED


def train_isolation_forest(
    X_train: np.ndarray,
    contamination: float = 0.01,
    random_state: int = RANDOM_SEED
) -> IsolationForest:
    """
    Train an IsolationForest model.
    
    Args:
        X_train: Training features (2D array)
        contamination: Expected proportion of anomalies (default: 0.01 = 1%)
        random_state: Random seed for reproducibility
    
    Returns:
        Trained IsolationForest model
    """
    model = IsolationForest(
        contamination=contamination,
        random_state=random_state,
        n_estimators=100
    )
    model.fit(X_train)
    return model


def train_with_scaler(
    X_train: np.ndarray,
    contamination: float = 0.01,
    random_state: int = RANDOM_SEED
) -> tuple[IsolationForest, StandardScaler]:
    """
    Train IsolationForest with feature scaling.
    
    Returns:
        Tuple of (model, scaler)
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    model = train_isolation_forest(X_train_scaled, contamination, random_state)
    
    return model, scaler


def save_model_artifacts(
    model: IsolationForest,
    scaler: StandardScaler,
    feature_columns: list[str],
    rolling_window: int,
    model_path: Path = MODEL_PATH,
    config_path: Path = FEATURE_CONFIG_PATH
):
    """Save model and feature configuration."""
    # Create models directory
    model_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save model and scaler together
    artifacts = {
        "model": model,
        "scaler": scaler
    }
    joblib.dump(artifacts, model_path)
    
    # Save feature configuration
    config = {
        "feature_columns": feature_columns,
        "rolling_window": rolling_window
    }
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    
    print(f"Model saved to {model_path}")
    print(f"Feature config saved to {config_path}")


def load_model_artifacts(
    model_path: Path = MODEL_PATH,
    config_path: Path = FEATURE_CONFIG_PATH
) -> tuple[IsolationForest, StandardScaler, Dict[str, Any]]:
    """
    Load model and feature configuration.
    
    Returns:
        Tuple of (model, scaler, config_dict)
    """
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not config_path.exists():
        raise FileNotFoundError(f"Feature config file not found: {config_path}")
    
    artifacts = joblib.load(model_path)
    model = artifacts["model"]
    scaler = artifacts["scaler"]
    
    with open(config_path, "r") as f:
        config = json.load(f)
    
    return model, scaler, config
