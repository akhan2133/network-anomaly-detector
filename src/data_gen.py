"""Generate synthetic telecom-style network time-series data with realistic anomalies."""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Tuple
from pathlib import Path

from .config import RAW_DATA_PATH, RANDOM_SEED


@dataclass
class GenConfig:
    """Configuration for data generation."""
    start: str = "2025-01-01"
    seed: int = RANDOM_SEED
    regions: Tuple[str, ...] = ("NA", "EU", "APAC")
    freq: str = "5min"
    days: int = 14
    anomalies_per_region: int = 6
    min_window: int = 6  # 30 minutes (6 * 5min)
    max_window: int = 18  # 90 minutes (18 * 5min)


def _daily_cycle(t: pd.DatetimeIndex) -> np.ndarray:
    """Generate daily cycle signal (peak during day, low at night)."""
    hours = t.hour + t.minute / 60.0
    # Sinusoidal cycle: peak around 2pm, low around 3am
    cycle = np.sin(2 * np.pi * (hours - 6) / 24) * 0.5 + 1.0
    return cycle


def _generate_normal_metrics(
    timestamps: pd.DatetimeIndex,
    region: str,
    rng: np.random.Generator
) -> pd.DataFrame:
    """Generate normal network metrics with realistic correlations."""
    n = len(timestamps)
    daily_cycle = _daily_cycle(timestamps)
    
    # Base traffic with daily cycle + region-specific baseline
    region_baselines = {"NA": 1000, "EU": 800, "APAC": 1200}
    traffic_base = region_baselines.get(region, 1000)
    traffic_mbps = traffic_base * daily_cycle * (0.9 + 0.2 * rng.random(n))
    
    # Active users correlate with traffic
    active_users = (traffic_mbps / 10.0) * (0.8 + 0.4 * rng.random(n))
    
    # Latency increases with traffic (congestion effect)
    latency_base = 20 + 5 * (traffic_mbps / traffic_base - 1.0)
    latency_ms = latency_base + rng.normal(0, 3, n)
    latency_ms = np.maximum(latency_ms, 5.0)  # Minimum 5ms
    
    # Error rate increases slightly with latency
    error_rate = 0.001 + 0.0005 * (latency_ms / 20.0 - 1.0) + rng.exponential(0.0003, n)
    error_rate = np.maximum(error_rate, 0.0)
    
    # Packet loss correlates with error rate
    packet_loss = error_rate * 0.3 + rng.exponential(0.0001, n)
    packet_loss = np.maximum(packet_loss, 0.0)
    
    return pd.DataFrame({
        "timestamp": timestamps,
        "region": region,
        "traffic_mbps": traffic_mbps,
        "latency_ms": latency_ms,
        "error_rate": error_rate,
        "packet_loss": packet_loss,
        "active_users": active_users,
    })


def _inject_latency_spike(
    df: pd.DataFrame,
    start_idx: int,
    window_size: int,
    rng: np.random.Generator
) -> pd.DataFrame:
    """Inject latency_spike anomaly."""
    end_idx = min(start_idx + window_size, len(df))
    multiplier_latency = rng.uniform(3.0, 7.0)
    multiplier_error = rng.uniform(2.0, 5.0)
    multiplier_loss = rng.uniform(1.5, 3.0)
    
    df.loc[start_idx:end_idx-1, "latency_ms"] *= multiplier_latency
    df.loc[start_idx:end_idx-1, "error_rate"] *= multiplier_error
    df.loc[start_idx:end_idx-1, "packet_loss"] *= multiplier_loss
    df.loc[start_idx:end_idx-1, "anomaly_type"] = "latency_spike"
    df.loc[start_idx:end_idx-1, "is_anomaly"] = 1
    
    return df


def _inject_traffic_drop_outage(
    df: pd.DataFrame,
    start_idx: int,
    window_size: int,
    rng: np.random.Generator
) -> pd.DataFrame:
    """Inject traffic_drop_outage anomaly."""
    end_idx = min(start_idx + window_size, len(df))
    multiplier_traffic = rng.uniform(0.02, 0.15)
    multiplier_users = rng.uniform(0.05, 0.2)
    multiplier_latency = rng.uniform(0.6, 1.4)
    
    df.loc[start_idx:end_idx-1, "traffic_mbps"] *= multiplier_traffic
    df.loc[start_idx:end_idx-1, "active_users"] *= multiplier_users
    df.loc[start_idx:end_idx-1, "latency_ms"] *= multiplier_latency
    df.loc[start_idx:end_idx-1, "anomaly_type"] = "traffic_drop_outage"
    df.loc[start_idx:end_idx-1, "is_anomaly"] = 1
    
    return df


def _inject_error_burst(
    df: pd.DataFrame,
    start_idx: int,
    window_size: int,
    rng: np.random.Generator
) -> pd.DataFrame:
    """Inject error_burst anomaly."""
    end_idx = min(start_idx + window_size, len(df))
    multiplier_error = rng.uniform(8.0, 15.0)
    multiplier_loss = rng.uniform(3.0, 8.0)
    multiplier_latency = rng.uniform(1.2, 2.5)
    
    df.loc[start_idx:end_idx-1, "error_rate"] *= multiplier_error
    df.loc[start_idx:end_idx-1, "packet_loss"] *= multiplier_loss
    df.loc[start_idx:end_idx-1, "latency_ms"] *= multiplier_latency
    df.loc[start_idx:end_idx-1, "anomaly_type"] = "error_burst"
    df.loc[start_idx:end_idx-1, "is_anomaly"] = 1
    
    return df


def generate_data(config: GenConfig | None = None) -> pd.DataFrame:
    """Generate synthetic network data with anomalies."""
    if config is None:
        config = GenConfig()
    
    rng = np.random.default_rng(config.seed)
    
    # Create timestamps
    start_date = pd.Timestamp(config.start)
    end_date = start_date + pd.Timedelta(days=config.days)
    timestamps = pd.date_range(start=start_date, end=end_date, freq=config.freq)
    
    all_data = []
    
    for region in config.regions:
        # Generate normal metrics
        df = _generate_normal_metrics(timestamps, region, rng)
        df["anomaly_type"] = "none"
        df["is_anomaly"] = 0
        
        # Inject anomalies
        anomaly_types = ["latency_spike", "traffic_drop_outage", "error_burst"]
        n_total = len(df)
        
        for _ in range(config.anomalies_per_region):
            # Choose random anomaly type
            anomaly_type = rng.choice(anomaly_types)
            window_size = rng.integers(config.min_window, config.max_window + 1)
            
            # Choose random start (leave buffer at start/end)
            buffer = window_size + 10
            start_idx = rng.integers(buffer, n_total - buffer)
            
            # Inject anomaly
            if anomaly_type == "latency_spike":
                df = _inject_latency_spike(df, start_idx, window_size, rng)
            elif anomaly_type == "traffic_drop_outage":
                df = _inject_traffic_drop_outage(df, start_idx, window_size, rng)
            elif anomaly_type == "error_burst":
                df = _inject_error_burst(df, start_idx, window_size, rng)
        
        all_data.append(df)
    
    # Combine all regions
    result = pd.concat(all_data, ignore_index=True)
    result = result.sort_values(["region", "timestamp"]).reset_index(drop=True)
    
    # Ensure columns are in correct order
    column_order = [
        "timestamp", "region", "traffic_mbps", "latency_ms", "error_rate",
        "packet_loss", "active_users", "anomaly_type", "is_anomaly"
    ]
    result = result[column_order]
    
    return result


def main():
    """Generate data and save to CSV."""
    print("Generating synthetic network data...")
    df = generate_data()
    
    # Create output directory
    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    # Save to CSV
    df.to_csv(RAW_DATA_PATH, index=False)
    print(f"Generated {len(df)} records")
    print(f"Anomaly rate: {df['is_anomaly'].mean():.2%}")
    print(f"Saved to {RAW_DATA_PATH}")


if __name__ == "__main__":
    main()
