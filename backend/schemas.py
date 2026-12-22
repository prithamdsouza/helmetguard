"""Pydantic API schemas for detection, tracking, incidents, zones, and telemetry."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

CanonicalLabel = Literal["helmet", "no_helmet", "person", "unknown"]
ComplianceStatus = Literal["compliant", "violation", "pending_violation", "helmet_only", "no_person"]


class DetectionItem(BaseModel):
    """Single tracked detection with normalized class label and compliance state."""

    track_id: Optional[int] = None
    x1: float
    y1: float
    x2: float
    y2: float
    label: CanonicalLabel
    raw_label: str
    confidence: float = Field(ge=0.0, le=1.0)
    in_zone: bool = True
    zone_names: List[str] = Field(default_factory=list)
    compliance_status: Optional[ComplianceStatus] = None
    associated_helmet_conf: Optional[float] = None
    consecutive_violations: int = 0


class FrameSummary(BaseModel):
    """Aggregated compliance metrics for one analyzed frame."""

    total_detections: int
    helmet_count: int
    no_helmet_count: int
    person_count: int
    active_tracks: int
    compliant_count: int
    pending_violations: int
    confirmed_violations: int
    compliance_rate: Optional[float] = None
    status: ComplianceStatus
    alert_active: bool


class LatencyBreakdown(BaseModel):
    """Per-stage processing time in milliseconds."""

    preprocess_ms: float
    inference_ms: float
    tracking_ms: float
    compliance_ms: float
    total_ms: float


class DetectionResponse(BaseModel):
    """Response payload for single-frame detection."""

    frame_id: int
    image_width: int
    image_height: int
    backend: str
    model_mode: str
    confidence_threshold: float
    iou_threshold: float
    detections: List[DetectionItem]
    summary: FrameSummary
    new_incidents: List["IncidentRecord"] = Field(default_factory=list)
    latency: LatencyBreakdown


class BatchDetectionResponse(BaseModel):
    """Response payload for batch frame inference."""

    count: int
    results: List[DetectionResponse]
    total_ms: float


class ZonePoint(BaseModel):
    """Normalized polygon vertex in [0, 1] image coordinates."""

    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)


class ZoneCreate(BaseModel):
    """Request model to create or update a safety ROI zone."""

    name: str = Field(min_length=1, max_length=64)
    points: List[ZonePoint] = Field(min_length=3, max_length=24)
    enabled: bool = True
    severity: Literal["high", "medium", "low"] = "high"


class ZoneRecord(ZoneCreate):
    """Persisted ROI zone."""

    id: int
    created_at: str


class IncidentRecord(BaseModel):
    """Persisted safety violation event."""

    id: int
    track_id: Optional[int] = None
    camera_id: str = "default"
    zone_name: str = "full_frame"
    severity: Literal["high", "medium", "low"] = "high"
    confidence: float
    bbox: Tuple[float, float, float, float]
    consecutive_frames: int
    acknowledged: bool = False
    notes: Optional[str] = None
    created_at: str


class IncidentAcknowledge(BaseModel):
    """Payload to acknowledge or annotate a safety incident."""

    acknowledged: bool = True
    notes: Optional[str] = Field(default=None, max_length=500)


class HealthResponse(BaseModel):
    """Liveness and readiness status payload."""

    status: Literal["ok", "degraded"]
    ready: bool
    backend: str
    model_loaded: bool
    model_mode: str
    class_names: Dict[int, str]
    uptime_seconds: float
    notes: Optional[str] = None


class ModelInfoResponse(BaseModel):
    """Model metadata, runtime configuration, and available reports."""

    backend: str
    model_path: str
    model_mode: str
    class_names: Dict[int, str]
    input_size: int
    default_conf_threshold: float
    default_iou_threshold: float
    violation_confirm_frames: int
    violation_clear_frames: int
    baseline_report: Optional[Dict[str, Any]] = None
    benchmark_report: Optional[Dict[str, Any]] = None


class TelemetryResponse(BaseModel):
    """Aggregated runtime performance metrics."""

    uptime_seconds: float
    total_frames: int
    dropped_frames: int
    total_detections: int
    total_violations_confirmed: int
    active_tracks: int
    current_fps: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    latency_mean_ms: float
    backend: str
    recent_incidents_count: int
