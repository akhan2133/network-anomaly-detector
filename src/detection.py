"""Inference and detection logic for anomaly detection."""

import numpy as np
import pandas as pd
from typing import List, Dict, Any
from pathlib import Path

from .models import load_model_artifacts
from .preprocess import preprocess
from .features import create_features
from .config import MODEL_PATH, FEATURE_CONFIG_PATH, ROLLING_WINDOW_SIZE


class AnomalyDetector:
    """Anomaly detection with explanation and action suggestions."""
    
    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        config_path: Path = FEATURE_CONFIG_PATH
    ):
        """Load model and configuration."""
        self.model, self.scaler, self.config = load_model_artifacts(model_path, config_path)
        self.feature_columns = self.config["feature_columns"]
        self.rolling_window = self.config.get("rolling_window", ROLLING_WINDOW_SIZE)
    
    def predict_records(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Predict anomalies for a list of records.
        
        Args:
            records: List of dicts with keys: timestamp, region, traffic_mbps,
                    latency_ms, error_rate, packet_loss, active_users
        
        Returns:
            List of dicts with keys: is_anomaly, score, anomaly_explanation,
            suggested_action, anomaly_type_guess
        """
        if not records:
            return []
        
        # Convert to DataFrame
        df = pd.DataFrame(records)
        
        # Preprocess
        df = preprocess(df)
        
        # Create features (need enough history for rolling windows)
        # For single/batch predictions, we need to handle rolling windows
        # For now, we'll create features assuming we have the full context
        feature_df = create_features(df, rolling_window=self.rolling_window, include_target=False)
        
        # Extract feature values
        if len(feature_df) == 0:
            # Not enough data for features
            return [self._empty_result() for _ in records]
        
        X = feature_df[self.feature_columns].values
        
        # Scale and predict
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)
        scores = self.model.score_samples(X_scaled)
        
        # Convert predictions: -1 = anomaly, 1 = normal
        is_anomaly = (predictions == -1).astype(int)
        
        # Generate explanations and actions
        results = []
        for i, (pred, score) in enumerate(zip(is_anomaly, scores)):
            row_dict = feature_df.iloc[i].to_dict()
            if pred == 1:
                explanation, action, anomaly_type = self._explain_anomaly(row_dict, score)
            else:
                explanation = "No significant anomalies detected."
                action = "no_action"
                anomaly_type = "none"
            
            results.append({
                "is_anomaly": int(pred),
                "score": float(score),
                "anomaly_explanation": explanation,
                "suggested_action": action,
                "anomaly_type_guess": anomaly_type
            })
        
        return results
    
    def _explain_anomaly(self, row_dict: Dict[str, Any], score: float) -> tuple[str, str, str]:
        """
        Generate explanation, action, and anomaly type guess.
        
        Uses heuristic rules based on feature values.
        """
        # Get metric values from row dictionary
        metrics = {
            "traffic_mbps": row_dict.get("traffic_mbps", 0),
            "latency_ms": row_dict.get("latency_ms", 0),
            "error_rate": row_dict.get("error_rate", 0),
            "packet_loss": row_dict.get("packet_loss", 0),
            "active_users": row_dict.get("active_users", 0),
        }
        
        # Get z-scores (higher = more anomalous)
        z_scores = {}
        for metric in metrics:
            zscore_col = f"{metric}_zscore"
            z_scores[metric] = row_dict.get(zscore_col, 0.0)
        
        # Identify which metrics are abnormal (z-score > 2 or < -2)
        abnormal_metrics = []
        for metric, zscore in z_scores.items():
            if abs(zscore) > 2.0:
                abnormal_metrics.append((metric, zscore))
        
        # Sort by absolute z-score
        abnormal_metrics.sort(key=lambda x: abs(x[1]), reverse=True)
        
        # Generate explanation
        explanation_parts = []
        if abnormal_metrics:
            top_metric, top_zscore = abnormal_metrics[0]
            sign = "elevated" if top_zscore > 0 else "depressed"
            explanation_parts.append(f"{top_metric.replace('_', ' ')} is {sign} (z-score: {top_zscore:.2f})")
            if len(abnormal_metrics) > 1:
                explanation_parts.append(f"{len(abnormal_metrics) - 1} other metrics also abnormal")
        else:
            explanation_parts.append("Multiple metrics show deviation patterns")
        
        explanation = ". ".join(explanation_parts) + "."
        
        # Determine anomaly type guess and action
        # Check for traffic drop (outage)
        if z_scores.get("traffic_mbps", 0) < -2.0 and z_scores.get("active_users", 0) < -1.5:
            anomaly_type = "traffic_drop_outage"
            action = "open_incident"
        # Check for error burst
        elif z_scores.get("error_rate", 0) > 3.0 or z_scores.get("packet_loss", 0) > 3.0:
            anomaly_type = "error_burst"
            action = "notify_oncall"
        # Check for latency spike
        elif z_scores.get("latency_ms", 0) > 2.5:
            anomaly_type = "latency_spike"
            action = "monitor" if z_scores.get("error_rate", 0) < 2.0 else "notify_oncall"
        else:
            anomaly_type = "unknown"
            action = "monitor"
        
        # Adjust action based on severity (score)
        if score < -0.5:  # Very anomalous
            if action == "monitor":
                action = "notify_oncall"
        
        return explanation, action, anomaly_type
    
    def _empty_result(self) -> Dict[str, Any]:
        """Return empty result structure."""
        return {
            "is_anomaly": 0,
            "score": 0.0,
            "anomaly_explanation": "Insufficient data for detection.",
            "suggested_action": "no_action",
            "anomaly_type_guess": "none"
        }


def predict_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convenience function to predict anomalies for records."""
    detector = AnomalyDetector()
    return detector.predict_records(records)
