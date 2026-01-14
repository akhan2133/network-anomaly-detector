"""Training script for anomaly detection model."""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import RAW_DATA_PATH, TRAIN_SPLIT_RATIO
from src.data_loader import load_raw_data
from src.preprocess import preprocess
from src.features import create_features, get_feature_columns
from src.models import train_with_scaler, save_model_artifacts


def time_split_by_region(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_SPLIT_RATIO
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data by time per region.
    
    For each region, take first train_ratio for training, rest for testing.
    """
    train_dfs = []
    test_dfs = []
    
    for region in df["region"].unique():
        region_df = df[df["region"] == region].copy()
        region_df = region_df.sort_values("timestamp")
        
        n = len(region_df)
        split_idx = int(n * train_ratio)
        
        train_dfs.append(region_df.iloc[:split_idx])
        test_dfs.append(region_df.iloc[split_idx:])
    
    train_df = pd.concat(train_dfs, ignore_index=True)
    test_df = pd.concat(test_dfs, ignore_index=True)
    
    return train_df, test_df


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> dict:
    """Evaluate model predictions."""
    # Convert IsolationForest predictions (-1 = anomaly, 1 = normal) to 0/1
    y_pred_binary = (y_pred == -1).astype(int)
    
    precision = precision_score(y_true, y_pred_binary, zero_division=0)
    recall = recall_score(y_true, y_pred_binary, zero_division=0)
    f1 = f1_score(y_true, y_pred_binary, zero_division=0)
    
    # For ROC-AUC, use decision_function scores (higher = more anomalous)
    # IsolationForest: lower score = more anomalous
    # We'll use -scores for AUC (flip so higher = more anomalous)
    try:
        roc_auc = roc_auc_score(y_true, -scores)
    except ValueError:
        roc_auc = 0.0
    
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc
    }


def main():
    """Main training function."""
    print("=" * 60)
    print("Training Anomaly Detection Model")
    print("=" * 60)
    
    # Load data
    print("\n1. Loading data...")
    df = load_raw_data()
    print(f"   Loaded {len(df)} records")
    
    # Preprocess
    print("\n2. Preprocessing...")
    df = preprocess(df)
    
    # Split by time per region (before feature creation to maintain timestamp)
    print("\n3. Splitting data (time-aware, per region)...")
    train_df_raw, test_df_raw = time_split_by_region(df, train_ratio=TRAIN_SPLIT_RATIO)
    print(f"   Train: {len(train_df_raw)} records")
    print(f"   Test: {len(test_df_raw)} records")
    
    # Create features on train and test separately
    print("\n4. Creating features...")
    train_df = create_features(train_df_raw, include_target=True)
    test_df = create_features(test_df_raw, include_target=True)
    feature_cols = get_feature_columns()
    print(f"   Created {len(feature_cols)} features")
    print(f"   Train features: {len(train_df)} records")
    print(f"   Test features: {len(test_df)} records")
    
    # Prepare training data
    X_train = train_df[feature_cols].values
    y_train = train_df["is_anomaly"].values if "is_anomaly" in train_df.columns else None
    
    # Estimate contamination from training data
    contamination = y_train.mean() if y_train is not None and y_train.sum() > 0 else 0.01
    contamination = max(0.001, min(0.1, contamination))  # Clamp between 0.1% and 10%
    print(f"\n5. Training model (contamination={contamination:.3f})...")
    
    # Train model
    model, scaler = train_with_scaler(X_train, contamination=contamination)
    
    # Evaluate on test set
    print("\n6. Evaluating on test set...")
    X_test = test_df[feature_cols].values
    y_test = test_df["is_anomaly"].values
    
    X_test_scaled = scaler.transform(X_test)
    y_pred = model.predict(X_test_scaled)
    scores = model.score_samples(X_test_scaled)
    
    metrics = evaluate_model(y_test, y_pred, scores)
    
    print("\n" + "=" * 60)
    print("Test Set Metrics:")
    print("=" * 60)
    print(f"  Precision:  {metrics['precision']:.4f}")
    print(f"  Recall:     {metrics['recall']:.4f}")
    print(f"  F1 Score:   {metrics['f1']:.4f}")
    print(f"  ROC-AUC:    {metrics['roc_auc']:.4f}")
    print("=" * 60)
    
    # Save model
    print("\n7. Saving model artifacts...")
    from src.config import ROLLING_WINDOW_SIZE
    save_model_artifacts(model, scaler, feature_cols, ROLLING_WINDOW_SIZE)
    
    print("\n✓ Training complete!")


if __name__ == "__main__":
    main()
