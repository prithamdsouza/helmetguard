"""HelmetGuard AI — FastAPI production inference, tracking, and telemetry service."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, Response

from backend.compliance.debouncer import ViolationDebouncer
from backend.compliance.engine import ComplianceEngine, infer_model_mode
from backend.config import Settings, get_settings
from backend.inference.base import DetectorEngine
from backend.inference.factory import build_engine
from backend.inference.preprocess import (
    ImageValidationError,
    decode_image_bytes,
    normalize_threshold,
)
from backend.logging_config import configure_logging
from backend.metrics.registry import MetricsRegistry
from backend.schemas import (
    BatchDetectionResponse,
    DetectionItem,
    DetectionResponse,
    FrameSummary,
    HealthResponse,
    IncidentAcknowledge,
    IncidentRecord,
    LatencyBreakdown,
    ModelInfoResponse,
    TelemetryResponse,
    ZoneCreate,
    ZoneRecord,
)
from backend.storage.incidents import IncidentStore
from backend.tracking.tracker import ByteStyleTracker

logger = logging.getLogger(__name__)


def _read_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


class PipelineService:
    """Coordinates preprocessing, inference, tracking, compliance, storage, and metrics."""

    def __init__(self, settings: Settings, engine: DetectorEngine) -> None:
        self.settings = settings
        self.engine = engine
        self.model_mode = infer_model_mode(engine.class_names, settings.model_mode)
        self.tracker = ByteStyleTracker(
            high_thresh=settings.track_high_thresh,
            low_thresh=settings.track_low_thresh,
            match_iou=settings.track_match_iou,
            max_age=settings.track_max_age,
            min_hits=settings.track_min_hits,
        )
        self.debouncer = ViolationDebouncer(
            confirm_frames=settings.violation_confirm_frames,
            clear_frames=settings.violation_clear_frames,
            cooldown_seconds=settings.incident_cooldown_seconds,
        )
        self.compliance = ComplianceEngine(debouncer=self.debouncer)
        self.store = IncidentStore(settings.db_path)
        self.metrics = MetricsRegistry()
        self._frame_seq = 0
        self._start_time = time.monotonic()

    @property
    def uptime_seconds(self) -> float:
        return round(max(0.0, time.monotonic() - self._start_time), 2)

    def reset_session(self) -> None:
        self.tracker.reset()
        self.debouncer.reset()

    def process_bytes(
        self,
        image_bytes: bytes,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        camera_id: str = "default",
    ) -> DetectionResponse:
        if not self.engine.loaded:
            raise HTTPException(
                status_code=503,
                detail=getattr(self.engine, "reason", "Inference model is not loaded."),
            )

        t0 = time.perf_counter()
        conf = normalize_threshold(conf_threshold, default=self.settings.default_conf_threshold)
        iou = normalize_threshold(iou_threshold, default=self.settings.default_iou_threshold)

        image = decode_image_bytes(
            image_bytes,
            max_bytes=self.settings.max_upload_bytes,
            max_dimension=self.settings.max_image_dimension,
        )
        t_pre = time.perf_counter()

        # Run detector slightly lower than display threshold so Stage-2 tracker recovery works.
        detect_conf = min(conf, self.settings.track_low_thresh) if self.tracker else conf
        raw_detections = self.engine.predict(
            image=image,
            conf_threshold=detect_conf,
            iou_threshold=iou,
        )
        t_inf = time.perf_counter()

        tracked = self.tracker.update(raw_detections)
        filtered = [d for d in tracked if d.confidence >= conf]
        t_trk = time.perf_counter()

        zones = self.store.get_zone_tuples()
        eval_result = self.compliance.evaluate(
            detections=filtered,
            image_width=image.width,
            image_height=image.height,
            model_mode=self.model_mode,
            zones=zones,
        )

        new_incidents: List[IncidentRecord] = []
        for event in eval_result.events:
            record = self.store.record_incident(
                track_id=event.track_id,
                zone_name=event.zone_name,
                severity=event.severity,
                confidence=event.confidence,
                bbox=event.bbox,
                consecutive_frames=event.consecutive_frames,
                camera_id=camera_id,
            )
            new_incidents.append(record)
        t_cmp = time.perf_counter()

        self._frame_seq += 1
        total_ms = (t_cmp - t0) * 1000.0
        self.metrics.record_frame(
            latency_ms=total_ms,
            detections_count=len(eval_result.detections),
            new_violations=len(new_incidents),
            active_tracks=self.tracker.active_count,
        )

        items = [
            DetectionItem(
                track_id=d.track_id,
                x1=round(d.x1, 2),
                y1=round(d.y1, 2),
                x2=round(d.x2, 2),
                y2=round(d.y2, 2),
                label=d.label,
                raw_label=d.raw_label,
                confidence=round(d.confidence, 4),
                in_zone=d.in_zone,
                zone_names=d.zone_names,
                compliance_status=d.compliance_status,  # type: ignore[arg-type]
                associated_helmet_conf=(
                    round(d.associated_helmet_conf, 4)
                    if d.associated_helmet_conf is not None
                    else None
                ),
                consecutive_violations=d.consecutive_violations,
            )
            for d in eval_result.detections
        ]

        summary = FrameSummary(
            total_detections=len(items),
            helmet_count=eval_result.helmet_count,
            no_helmet_count=eval_result.no_helmet_count,
            person_count=eval_result.person_count,
            active_tracks=self.tracker.active_count,
            compliant_count=eval_result.compliant_count,
            pending_violations=eval_result.pending_violations,
            confirmed_violations=eval_result.confirmed_violations,
            compliance_rate=eval_result.compliance_rate,
            status=eval_result.frame_status,  # type: ignore[arg-type]
            alert_active=eval_result.alert_active,
        )

        latency = LatencyBreakdown(
            preprocess_ms=round((t_pre - t0) * 1000.0, 2),
            inference_ms=round((t_inf - t_pre) * 1000.0, 2),
            tracking_ms=round((t_trk - t_inf) * 1000.0, 2),
            compliance_ms=round((t_cmp - t_trk) * 1000.0, 2),
            total_ms=round(total_ms, 2),
        )

        return DetectionResponse(
            frame_id=self._frame_seq,
            image_width=image.width,
            image_height=image.height,
            backend=self.engine.backend_name,
            model_mode=self.model_mode,
            confidence_threshold=round(conf, 4),
            iou_threshold=round(iou, 4),
            detections=items,
            summary=summary,
            new_incidents=new_incidents,
            latency=latency,
        )


def create_app(
    settings: Optional[Settings] = None,
    engine_override: Optional[DetectorEngine] = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = engine_override if engine_override is not None else build_engine(cfg)
        app.state.pipeline = PipelineService(cfg, engine)
        logger.info(
            "HelmetGuard service started",
            extra={
                "extra_fields": {
                    "backend": engine.backend_name,
                    "loaded": engine.loaded,
                    "model_mode": app.state.pipeline.model_mode,
                }
            },
        )
        yield
        logger.info("HelmetGuard service shutting down")

    app = FastAPI(
        title="HelmetGuard AI Inference API",
        description=(
            "Real-time PPE helmet compliance detection, multi-object tracking, "
            "ROI zone enforcement, temporal violation debouncing, and telemetry."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if cfg.allow_all_origins else cfg.cors_origins,
        allow_credentials=not cfg.allow_all_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _pipeline() -> PipelineService:
        return app.state.pipeline

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    async def health() -> HealthResponse:
        pipe = _pipeline()
        return HealthResponse(
            status="ok" if pipe.engine.loaded else "degraded",
            ready=pipe.engine.loaded,
            backend=pipe.engine.backend_name,
            model_loaded=pipe.engine.loaded,
            model_mode=pipe.model_mode,
            class_names=pipe.engine.class_names,
            uptime_seconds=pipe.uptime_seconds,
            notes=getattr(pipe.engine, "reason", None),
        )

    @app.get("/ready", tags=["System"])
    async def ready() -> Response:
        pipe = _pipeline()
        if pipe.engine.loaded:
            return Response(content='{"ready":true}', media_type="application/json", status_code=200)
        return Response(content='{"ready":false}', media_type="application/json", status_code=503)

    @app.get("/metrics", response_class=PlainTextResponse, tags=["System"])
    async def metrics() -> PlainTextResponse:
        pipe = _pipeline()
        return PlainTextResponse(
            content=pipe.metrics.render_prometheus(pipe.engine.backend_name),
            media_type="text/plain; version=0.0.4",
        )

    @app.get("/api/v1/telemetry", response_model=TelemetryResponse, tags=["System"])
    async def telemetry() -> TelemetryResponse:
        pipe = _pipeline()
        snap = pipe.metrics.snapshot()
        return TelemetryResponse(
            uptime_seconds=float(snap["uptime_seconds"]),
            total_frames=int(snap["total_frames"]),
            dropped_frames=int(snap["dropped_frames"]),
            total_detections=int(snap["total_detections"]),
            total_violations_confirmed=int(snap["total_violations_confirmed"]),
            active_tracks=int(snap["active_tracks"]),
            current_fps=float(snap["current_fps"]),
            latency_p50_ms=float(snap["latency_p50_ms"]),
            latency_p95_ms=float(snap["latency_p95_ms"]),
            latency_p99_ms=float(snap["latency_p99_ms"]),
            latency_mean_ms=float(snap["latency_mean_ms"]),
            backend=pipe.engine.backend_name,
            recent_incidents_count=pipe.store.count_incidents(),
        )

    @app.get("/api/v1/model-info", response_model=ModelInfoResponse, tags=["Model"])
    async def model_info() -> ModelInfoResponse:
        pipe = _pipeline()
        return ModelInfoResponse(
            backend=pipe.engine.backend_name,
            model_path=pipe.engine.model_path,
            model_mode=pipe.model_mode,
            class_names=pipe.engine.class_names,
            input_size=pipe.settings.input_size,
            default_conf_threshold=pipe.settings.default_conf_threshold,
            default_iou_threshold=pipe.settings.default_iou_threshold,
            violation_confirm_frames=pipe.settings.violation_confirm_frames,
            violation_clear_frames=pipe.settings.violation_clear_frames,
            baseline_report=_read_json_if_exists(pipe.settings.baseline_report_path),
            benchmark_report=_read_json_if_exists(pipe.settings.benchmark_report_path),
        )

    @app.post("/api/v1/session/reset", tags=["Inference"])
    async def reset_session() -> Dict[str, str]:
        _pipeline().reset_session()
        return {"status": "reset"}

    @app.post("/api/v1/detect", response_model=DetectionResponse, tags=["Inference"])
    async def detect(
        frame: UploadFile = File(...),
        confidence_threshold: Optional[float] = Form(default=None),
        iou_threshold: Optional[float] = Form(default=None),
        camera_id: str = Form(default="default"),
    ) -> DetectionResponse:
        pipe = _pipeline()
        data = await frame.read()
        try:
            return pipe.process_bytes(
                data,
                conf_threshold=confidence_threshold,
                iou_threshold=iou_threshold,
                camera_id=camera_id,
            )
        except (ImageValidationError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/detect/batch", response_model=BatchDetectionResponse, tags=["Inference"])
    async def detect_batch(
        frames: List[UploadFile] = File(...),
        confidence_threshold: Optional[float] = Form(default=None),
        iou_threshold: Optional[float] = Form(default=None),
        camera_id: str = Form(default="batch"),
    ) -> BatchDetectionResponse:
        pipe = _pipeline()
        if len(frames) > pipe.settings.max_batch_size:
            raise HTTPException(
                status_code=400,
                detail=f"Batch size exceeds limit ({pipe.settings.max_batch_size}).",
            )
        t0 = time.perf_counter()
        results: List[DetectionResponse] = []
        try:
            for item in frames:
                data = await item.read()
                results.append(
                    pipe.process_bytes(
                        data,
                        conf_threshold=confidence_threshold,
                        iou_threshold=iou_threshold,
                        camera_id=camera_id,
                    )
                )
        except (ImageValidationError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return BatchDetectionResponse(
            count=len(results),
            results=results,
            total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    # Backward-compatible legacy route so existing clients continue working.
    @app.post("/detect", response_model=DetectionResponse, tags=["Legacy"])
    async def detect_legacy(
        frame: UploadFile = File(...),
        confidence_threshold: Optional[float] = Form(default=None),
    ) -> DetectionResponse:
        return await detect(frame=frame, confidence_threshold=confidence_threshold)

    @app.get("/api/v1/incidents", response_model=List[IncidentRecord], tags=["Incidents"])
    async def list_incidents(
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        acknowledged: Optional[bool] = Query(default=None),
        severity: Optional[str] = Query(default=None),
        zone_name: Optional[str] = Query(default=None),
    ) -> List[IncidentRecord]:
        return _pipeline().store.list_incidents(
            limit=limit,
            offset=offset,
            acknowledged=acknowledged,
            severity=severity,
            zone_name=zone_name,
        )

    @app.patch("/api/v1/incidents/{incident_id}", response_model=IncidentRecord, tags=["Incidents"])
    async def acknowledge_incident(
        incident_id: int, payload: IncidentAcknowledge
    ) -> IncidentRecord:
        updated = _pipeline().store.acknowledge_incident(
            incident_id, acknowledged=payload.acknowledged, notes=payload.notes
        )
        if updated is None:
            raise HTTPException(status_code=404, detail="Incident not found.")
        return updated

    @app.get("/api/v1/incidents/export", tags=["Incidents"])
    async def export_incidents(format: str = Query(default="csv")) -> Response:
        store = _pipeline().store
        if format.lower() == "json":
            items = [i.model_dump() for i in store.list_incidents(limit=500)]
            return Response(
                content=json.dumps(items, indent=2),
                media_type="application/json",
                headers={"Content-Disposition": "attachment; filename=helmetguard-incidents.json"},
            )
        return Response(
            content=store.export_incidents_csv(),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=helmetguard-incidents.csv"},
        )

    @app.get("/api/v1/zones", response_model=List[ZoneRecord], tags=["Zones"])
    async def list_zones() -> List[ZoneRecord]:
        return _pipeline().store.list_zones()

    @app.post("/api/v1/zones", response_model=ZoneRecord, tags=["Zones"])
    async def upsert_zone(payload: ZoneCreate) -> ZoneRecord:
        return _pipeline().store.upsert_zone(payload)

    @app.delete("/api/v1/zones/{zone_id}", tags=["Zones"])
    async def delete_zone(zone_id: int) -> Dict[str, Any]:
        deleted = _pipeline().store.delete_zone(zone_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Zone not found.")
        return {"deleted": True, "id": zone_id}

    @app.websocket("/ws/stream")
    async def stream_ws(
        websocket: WebSocket,
        confidence_threshold: Optional[float] = Query(default=None),
        iou_threshold: Optional[float] = Query(default=None),
        camera_id: str = Query(default="webcam"),
    ) -> None:
        """Bi-directional WebSocket endpoint with latest-frame backpressure.

        If a client pushes frames faster than inference completes, stale queued
        bytes are dropped and counted in `helmetguard_frames_dropped_total`.
        """
        await websocket.accept()
        pipe = _pipeline()
        conf = normalize_threshold(confidence_threshold, default=pipe.settings.default_conf_threshold)
        iou = normalize_threshold(iou_threshold, default=pipe.settings.default_iou_threshold)
        busy_lock = asyncio.Lock()

        try:
            while True:
                message = await websocket.receive()
                if "text" in message and message["text"]:
                    try:
                        cmd = json.loads(message["text"])
                        if "confidence_threshold" in cmd:
                            conf = normalize_threshold(cmd["confidence_threshold"], default=conf)
                        if "iou_threshold" in cmd:
                            iou = normalize_threshold(cmd["iou_threshold"], default=iou)
                        if cmd.get("action") == "reset":
                            pipe.reset_session()
                    except (json.JSONDecodeError, ValueError) as exc:
                        await websocket.send_json({"error": str(exc)})
                    continue

                frame_bytes = message.get("bytes")
                if not frame_bytes:
                    continue

                if busy_lock.locked():
                    pipe.metrics.record_drop()
                    continue

                async with busy_lock:
                    try:
                        result = await asyncio.to_thread(
                            pipe.process_bytes,
                            frame_bytes,
                            conf,
                            iou,
                            camera_id,
                        )
                        await websocket.send_json(result.model_dump())
                    except HTTPException as exc:
                        await websocket.send_json({"error": exc.detail, "status_code": exc.status_code})
                    except (ImageValidationError, ValueError) as exc:
                        await websocket.send_json({"error": str(exc), "status_code": 400})
        except WebSocketDisconnect:
            logger.info("WebSocket client disconnected")

    return app


app = create_app()
