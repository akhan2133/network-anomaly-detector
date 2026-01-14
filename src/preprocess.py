"""Preprocessing utilities for network log data."""

import pandas as pd


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess network log data.
    
    - Ensure timestamp is datetime
    - Ensure region is string
    - Sort by region and timestamp
    """
    df = df.copy()
    
    # Convert timestamp to datetime if it's a string
    if df["timestamp"].dtype == "object":
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    
    # Ensure region is string
    df["region"] = df["region"].astype(str)
    
    # Sort by region and timestamp
    df = df.sort_values(["region", "timestamp"]).reset_index(drop=True)
    
    return df
