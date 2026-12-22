"""Environment-driven application configuration with safe path resolution."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parent.parent


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_list(value: str | None, default: List[str]) -> List[str]:
    if not value:
        return list(default)
    return [item.strip() for item in value.split(",") if item.strip()]


def _default_model_path() -> Path:
    env_override = os.getenv("MODEL_PATH")
    if env_override:
        return Path(env_override)
    multiclass_candidate = REPO_ROOT / "models" / "helmet_face_11s.pt"
    if multiclass_candidate.exists():
        return multiclass_candidate
    return REPO_ROOT / "runs" / "detect" / "train" / "weights" / "best.pt"


@dataclass
class Settings:
    """Centralized runtime settings loaded from environment variables."""

    app_name: str = "HelmetGuard AI Inference Service"
    environment: str = field(default_factory=lambda: os.getenv("ENVIRONMENT", "development"))
    host: str = field(default_factory=lambda: os.getenv("HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: int(os.getenv("PORT", "8000")))
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    # Inference engine configuration
    inference_backend: str = field(default_factory=lambda: os.getenv("INFERENCE_BACKEND", "auto").lower())
    model_path: Path = field(default_factory=_default_model_path)
    onnx_model_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("ONNX_MODEL_PATH", str(REPO_ROOT / "artifacts" / "helmet_best.onnx"))
        )
    )
    person_model_path: str = field(default_factory=lambda: os.getenv("PERSON_MODEL_PATH", ""))
    model_mode: str = field(default_factory=lambda: os.getenv("MODEL_MODE", "auto").lower())
    device: str = field(default_factory=lambda: os.getenv("DEVICE", "auto"))
    input_size: int = field(default_factory=lambda: int(os.getenv("INPUT_SIZE", "640")))
    default_conf_threshold: float = field(default_factory=lambda: float(os.getenv("CONF_THRESHOLD", "0.55")))
    default_iou_threshold: float = field(default_factory=lambda: float(os.getenv("IOU_THRESHOLD", "0.45")))
    warmup_runs: int = field(default_factory=lambda: int(os.getenv("WARMUP_RUNS", "2")))

    # Tracking and temporal compliance hysteresis
    track_high_thresh: float = field(default_factory=lambda: float(os.getenv("TRACK_HIGH_THRESH", "0.50")))
    track_low_thresh: float = field(default_factory=lambda: float(os.getenv("TRACK_LOW_THRESH", "0.15")))
    track_match_iou: float = field(default_factory=lambda: float(os.getenv("TRACK_MATCH_IOU", "0.25")))
    track_max_age: int = field(default_factory=lambda: int(os.getenv("TRACK_MAX_AGE", "15")))
    track_min_hits: int = field(default_factory=lambda: int(os.getenv("TRACK_MIN_HITS", "1")))
    violation_confirm_frames: int = field(default_factory=lambda: int(os.getenv("VIOLATION_CONFIRM_FRAMES", "4")))
    violation_clear_frames: int = field(default_factory=lambda: int(os.getenv("VIOLATION_CLEAR_FRAMES", "3")))
    incident_cooldown_seconds: float = field(default_factory=lambda: float(os.getenv("INCIDENT_COOLDOWN_SECONDS", "15.0")))

    # Input validation guards
    max_upload_bytes: int = field(default_factory=lambda: int(os.getenv("MAX_UPLOAD_BYTES", str(12 * 1024 * 1024))))
    max_image_dimension: int = field(default_factory=lambda: int(os.getenv("MAX_IMAGE_DIMENSION", "4096")))
    max_batch_size: int = field(default_factory=lambda: int(os.getenv("MAX_BATCH_SIZE", "8")))

    # Persistence and reports
    db_path: Path = field(
        default_factory=lambda: Path(os.getenv("DB_PATH", str(REPO_ROOT / "data" / "helmetguard.db")))
    )
    baseline_report_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("BASELINE_REPORT_PATH", str(REPO_ROOT / "data" / "baseline_report.json"))
        )
    )
    benchmark_report_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("BENCHMARK_REPORT_PATH", str(REPO_ROOT / "data" / "benchmark_report.json"))
        )
    )

    # CORS
    cors_origins: List[str] = field(
        default_factory=lambda: _parse_list(
            os.getenv("CORS_ORIGINS"),
            ["http://localhost:3000", "http://127.0.0.1:3000", "http://localhost:3001", "http://127.0.0.1:3001"],
        )
    )
    allow_all_origins: bool = field(
        default_factory=lambda: _parse_bool(os.getenv("CORS_ALLOW_ALL"), False)
    )


def get_settings() -> Settings:
    """Return a freshly evaluated Settings object."""
    return Settings()
