"""FastAPI service for anomaly detection."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Dict, Any
from datetime import datetime

from .detection import AnomalyDetector
from .config import MODEL_PATH

app = FastAPI(title="Network Anomaly Agent", version="1.0.0")

# Initialize detector (will load on first request)
_detector: AnomalyDetector | None = None


def get_detector() -> AnomalyDetector:
    """Get or initialize the detector."""
    global _detector
    if _detector is None:
        try:
            _detector = AnomalyDetector()
        except FileNotFoundError as e:
            raise HTTPException(
                status_code=503,
                detail=f"Model not loaded: {str(e)}. Please train the model first."
            )
    return _detector


class NetworkRecord(BaseModel):
    """Schema for a single network record."""
    timestamp: str | datetime
    region: str
    traffic_mbps: float = Field(..., gt=0)
    latency_ms: float = Field(..., gt=0)
    error_rate: float = Field(..., ge=0)
    packet_loss: float = Field(..., ge=0)
    active_users: float = Field(..., ge=0)


class DetectRequest(BaseModel):
    """Request body for /detect endpoint."""
    records: List[NetworkRecord]


class DetectionResult(BaseModel):
    """Response schema for a single detection result."""
    is_anomaly: int
    score: float
    anomaly_explanation: str
    suggested_action: str
    anomaly_type_guess: str


class DetectResponse(BaseModel):
    """Response schema for /detect endpoint."""
    results: List[DetectionResult]


@app.get("/health")
def health():
    """Health check endpoint."""
    return {"status": "ok", "service": "network-anomaly-agent"}


@app.post("/detect", response_model=DetectResponse)
def detect(request: DetectRequest) -> DetectResponse:
    """
    Detect anomalies in network records.
    
    Accepts a list of network records and returns anomaly detection results
    with explanations and suggested actions.
    """
    detector = get_detector()
    
    # Convert Pydantic models to dicts
    records = [record.model_dump() for record in request.records]
    
    # Predict
    results = detector.predict_records(records)
    
    # Convert to response models
    detection_results = [
        DetectionResult(**result) for result in results
    ]
    
    return DetectResponse(results=detection_results)
