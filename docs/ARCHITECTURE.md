# HelmetGuard Architecture

## System Overview

HelmetGuard replaces a single-file synchronous Flask wrapper with a modular, observable computer vision inference service paired with a daylight Swiss optical safety console.

```mermaid
flowchart LR
    subgraph Client["Optical Safety Console (Next.js)"]
        Src["Baseline Audit / Live Camera / Upload Frame"]
        Dock["Glass Instrument Dock & ROI Polygon Drawer"]
        Canvas["Managed RAF Canvas Overlay"]
        Views["Monitor · Incidents · Model Lab · Pipeline & Ops"]
        Static["public/artifacts (Verified Training Plots)"]
    end

    subgraph API["FastAPI Inference Service"]
        WS["WebSocket /ws/stream (Latest-Frame Backpressure)"]
        REST["REST /api/v1/detect, Batch & Legacy /detect"]
        Pre["Image Validation & Threshold Normalization"]
        Inf["DetectorEngine (ONNX Runtime / Ultralytics / Unavailable)"]
        Trk["ByteStyleTracker (Kalman + Two-Stage IoU)"]
        Cmp["ComplianceEngine (ROI + Head Association)"]
        Deb["ViolationDebouncer (Temporal Hysteresis + Cooldown)"]
        DB["SQLite WAL Store (Incidents & Zones)"]
        Met["MetricsRegistry (P50/P95/P99, FPS, Prometheus)"]
    end

    Src --> WS
    Src --> REST
    Dock --> Canvas
    WS --> Pre
    REST --> Pre
    Pre --> Inf --> Trk --> Cmp --> Deb
    Deb --> DB
    Deb --> Met
    Deb --> Canvas
    DB --> Views
    Met --> Views
    Static --> Views
```

## Key Architecture Decisions

### 1. Latest-Frame Backpressure over Polling Intervals
The original client dispatched overlapping `fetch` requests on a fixed interval with zero concurrency control, letting stale responses overwrite newer boxes and saturate the server. HelmetGuard uses a single-in-flight WebSocket pump on the client (`inFlightRef`) and a non-blocking `asyncio.Lock` on `/ws/stream` that drops stale queued frames while incrementing `helmetguard_frames_dropped_total`.

### 2. Three Explicit Compliance Modes
- `multi_class`: Direct detection of `helmet` and `no_helmet` classes.
- `dual_stage`: Combines a `person` detector with a `helmet` detector, associating helmets to each person's upper head region (`head_region_box`) using weighted containment and IoU.
- `helmet_only`: Single-class fallback when only helmet weights exist. Honestly reports helmet detections without fabricating false "no helmet" alarms on empty frames.

### 3. Temporal Hysteresis Debouncing & Cooldown
Single-frame detector flicker creates unacceptable alarm fatigue. `ViolationDebouncer` enforces:
- `VIOLATION_CONFIRM_FRAMES` consecutive violation frames before confirming an alert.
- `VIOLATION_CLEAR_FRAMES` consecutive compliant frames before clearing a confirmed violation.
- `INCIDENT_COOLDOWN_SECONDS` per-track cooldown before persisting another incident row.

### 4. Pluggable Inference Abstraction & Honest Degradation
`DetectorEngine` isolates model execution behind a minimal interface (`predict`, `warmup`, `class_names`). `build_engine()` prefers ONNX Runtime when exported weights exist and falls back to Ultralytics weights without requiring frontend changes. When neither ML runtime is installed, `UnavailableEngine` reports `status: "degraded"` / `ready: false` on `/health` and returns `503` on inference routes rather than fabricating mock detections.

### 5. Single-Hit Tracking Default for Hybrid Streams
`TRACK_MIN_HITS` defaults to `1` so both single still-image uploads (`/api/v1/detect`) and the first frame of a live stream return detections immediately while still assigning persistent IDs for subsequent frames. It can be raised via environment variable for high-noise CCTV deployments.

### 6. Pure-Logic Verification Boundary
Geometry, canonical label normalization, Kalman tracking, debouncing, image/threshold preprocessing, SQLite persistence, and MLOps analysis scripts avoid hard import-time coupling to heavy ML runtimes. This enables fast unit and FastAPI integration testing (`31` tests) in CI using only `backend/requirements-lite.txt` and `backend/requirements-dev.txt`.

### 7. Daylight Optical Console & Grounded Model Lab
The frontend adopts a high-clarity daylight Swiss design (porcelain cards, vermilion safety accents, Instrument Sans / Instrument Serif / JetBrains Mono typography, optical darkroom viewfinder with millimeter ticks and floating glass dock). Instead of inventing fake demo telemetry when inference weights aren't loaded, **Monitor** defaults to a **Baseline Audit** view showcasing real validation artifacts staged in `public/artifacts/`, and **Model Lab** reads verified metrics directly from `data/baseline_report.json` (served by `/api/v1/model-info` with a static bundled fallback when offline).

### 8. Local Origin Compatibility & CORS Safety
`backend/config.py` explicitly allows `localhost` and `127.0.0.1` on ports `3000` and `3001` via `CORS_ORIGINS` with credentials enabled when `CORS_ALLOW_ALL=false`. This allows smooth local development and production previews even when port `3000` is already bound by another process.

## Failure Modes & Mitigations

| Failure Mode | Mitigation |
| --- | --- |
| Label mismatch (`motorcycle-helmets` vs. `helmet`) | Canonical regex-based `normalize_label()` evaluates negative tokens (`no_helmet`, `without_helmet`, etc.) before positive ones |
| Threshold scale confusion (`0.75` divided by `100`) | `normalize_threshold()` accepts either `[0, 1]` or `[1, 100]` explicitly and rejects out-of-range inputs |
| Empty frame false alarm | Mode-aware `ComplianceEngine` never alerts when no monitored subject is present |
| Duplicate RAF render loops / memory leak | Single managed `requestAnimationFrame` loop with cancellation on unmount |
| Single-image upload suppressing detections | `TRACK_MIN_HITS` defaults to `1` so first-frame detections emit cleanly |
| Corrupted or oversized image upload | Pillow verification, `MAX_UPLOAD_BYTES` payload cap, and `MAX_IMAGE_DIMENSION` guardrails |
| Incident database flooding | Per-track cooldown plus SQLite WAL mode with thread locking |
| Misleading offline/demo UI | Explicit `API READY` / `API ONLINE` (degraded) / `API OFFLINE` pill; honest error banners without fake boxes |

## Runtime Configuration Reference

All settings live in `backend/config.py` and are configured via environment variables:

- **Service**: `ENVIRONMENT`, `HOST`, `PORT`, `LOG_LEVEL`, `CORS_ORIGINS`, `CORS_ALLOW_ALL`
- **Inference**: `INFERENCE_BACKEND`, `MODEL_PATH`, `ONNX_MODEL_PATH`, `PERSON_MODEL_PATH`, `MODEL_MODE`, `DEVICE`, `INPUT_SIZE`, `CONF_THRESHOLD`, `IOU_THRESHOLD`, `WARMUP_RUNS`
- **Tracking & Hysteresis**: `TRACK_HIGH_THRESH`, `TRACK_LOW_THRESH`, `TRACK_MATCH_IOU`, `TRACK_MAX_AGE`, `TRACK_MIN_HITS`, `VIOLATION_CONFIRM_FRAMES`, `VIOLATION_CLEAR_FRAMES`, `INCIDENT_COOLDOWN_SECONDS`
- **Guards & Storage**: `MAX_UPLOAD_BYTES`, `MAX_IMAGE_DIMENSION`, `MAX_BATCH_SIZE`, `DB_PATH`, `BASELINE_REPORT_PATH`, `BENCHMARK_REPORT_PATH`
