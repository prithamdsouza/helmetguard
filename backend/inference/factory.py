"""Inference engine factory selecting ONNX Runtime or PyTorch/Ultralytics."""

from __future__ import annotations

import logging

from backend.config import Settings
from backend.inference.base import DetectorEngine, UnavailableEngine

logger = logging.getLogger(__name__)


def build_engine(settings: Settings) -> DetectorEngine:
    """Instantiate the best available inference backend without crashing the API."""
    preference = settings.inference_backend

    def _try_onnx() -> DetectorEngine | None:
        if not settings.onnx_model_path.exists():
            return None
        try:
            from backend.inference.onnx_engine import OnnxRuntimeEngine

            return OnnxRuntimeEngine(
                model_path=settings.onnx_model_path,
                device=settings.device,
                input_size=settings.input_size,
            )
        except Exception as exc:
            logger.warning(
                "ONNX engine unavailable",
                extra={"extra_fields": {"error": str(exc), "path": str(settings.onnx_model_path)}},
            )
            return None

    def _try_ultralytics() -> DetectorEngine | None:
        if not settings.model_path.exists():
            return None
        try:
            from backend.inference.ultralytics_engine import UltralyticsEngine

            return UltralyticsEngine(
                model_path=settings.model_path,
                person_model_path=settings.person_model_path,
                device=settings.device,
                input_size=settings.input_size,
            )
        except Exception as exc:
            logger.warning(
                "Ultralytics engine unavailable",
                extra={"extra_fields": {"error": str(exc), "path": str(settings.model_path)}},
            )
            return None

    engine: DetectorEngine | None = None
    if preference == "onnx":
        engine = _try_onnx()
    elif preference == "ultralytics":
        engine = _try_ultralytics()
    else:
        # Auto mode prefers ONNX Runtime when exported weights exist, else PyTorch weights.
        engine = _try_onnx() or _try_ultralytics()

    if engine is not None:
        if settings.warmup_runs > 0:
            try:
                engine.warmup(input_size=settings.input_size, runs=settings.warmup_runs)
            except Exception as exc:
                logger.warning("Warmup skipped", extra={"extra_fields": {"error": str(exc)}})
        return engine

    reason = (
        f"No inference backend ready (preference='{preference}', "
        f"model='{settings.model_path}', onnx='{settings.onnx_model_path}'). "
        "Install backend dependencies and provide model weights."
    )
    logger.warning(reason)
    return UnavailableEngine(reason=reason, model_path=str(settings.model_path))
