"""Configuration constants for the network anomaly detection system."""

from pathlib import Path

# Base paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

RAW_DATA_PATH = RAW_DATA_DIR / "network_logs.csv"

# Model paths
MODEL_PATH = MODELS_DIR / "isolation_forest.joblib"
FEATURE_CONFIG_PATH = MODELS_DIR / "feature_config.json"

# Reproducibility
RANDOM_SEED = 42

# Feature engineering
ROLLING_WINDOW_SIZE = 12  # 12 * 5min = 1 hour

# Training
TRAIN_SPLIT_RATIO = 0.7  # First 70% for training, last 30% for testing
