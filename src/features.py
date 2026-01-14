"""Feature engineering for anomaly detection."""

import pandas as pd
import numpy as np
from typing import List

from .config import ROLLING_WINDOW_SIZE


def create_features(
    df: pd.DataFrame,
    rolling_window: int = ROLLING_WINDOW_SIZE,
    include_target: bool = True
) -> pd.DataFrame:
    """
    Create features for anomaly detection.
    
    Features include:
    - Raw metrics
    - Rolling statistics (mean, std) per region
    - Deltas (current - rolling_mean)
    
    Args:
        df: Input DataFrame with columns: timestamp, region, traffic_mbps, latency_ms,
            error_rate, packet_loss, active_users
        rolling_window: Window size for rolling statistics (default: 12 = 1 hour)
        include_target: Whether to include is_anomaly if present
    
    Returns:
        DataFrame with feature columns
    """
    df = df.copy()
    
    # Metrics to create rolling features for
    metrics = ["traffic_mbps", "latency_ms", "error_rate", "packet_loss", "active_users"]
    
    # Group by region and compute rolling statistics
    for region in df["region"].unique():
        mask = df["region"] == region
        region_df = df[mask].copy()
        region_df = region_df.sort_values("timestamp")
        
        for metric in metrics:
            # Rolling mean and std
            rolling_mean = region_df[metric].rolling(
                window=rolling_window, min_periods=1
            ).mean()
            rolling_std = region_df[metric].rolling(
                window=rolling_window, min_periods=1
            ).std().fillna(0)
            
            # Delta features
            delta = region_df[metric] - rolling_mean
            z_score = delta / (rolling_std + 1e-6)  # Avoid division by zero
            
            # Store in main dataframe
            df.loc[mask, f"{metric}_rolling_mean"] = rolling_mean.values
            df.loc[mask, f"{metric}_rolling_std"] = rolling_std.values
            df.loc[mask, f"{metric}_delta"] = delta.values
            df.loc[mask, f"{metric}_zscore"] = z_score.values
    
    # Select feature columns
    feature_cols = []
    for metric in metrics:
        feature_cols.extend([
            metric,
            f"{metric}_rolling_mean",
            f"{metric}_rolling_std",
            f"{metric}_delta",
            f"{metric}_zscore",
        ])
    
    # Create feature dataframe
    feature_df = df[["region"] + feature_cols].copy()
    
    # Add target if requested and present
    if include_target and "is_anomaly" in df.columns:
        feature_df["is_anomaly"] = df["is_anomaly"].values
    
    # Drop rows with NaN (from rolling window warmup - only first few rows)
    feature_df = feature_df.dropna().reset_index(drop=True)
    
    return feature_df


def get_feature_columns() -> List[str]:
    """Get list of feature column names (excluding region and target)."""
    metrics = ["traffic_mbps", "latency_ms", "error_rate", "packet_loss", "active_users"]
    feature_cols = []
    for metric in metrics:
        feature_cols.extend([
            metric,
            f"{metric}_rolling_mean",
            f"{metric}_rolling_std",
            f"{metric}_delta",
            f"{metric}_zscore",
        ])
    return feature_cols
