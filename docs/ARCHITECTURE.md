# HelmetGuard Architecture

## System Overview

HelmetGuard replaces a single-file synchronous Flask wrapper with a modular, observable computer vision inference service paired with a real-time safety operations console.

```mermaid
flowchart LR
    subgraph Client["Safety Telemetry Console (Next.js)"]
        Cam["Webcam / Image Upload"]
        Canvas["Canvas Overlay (Boxes, Track IDs, ROI)"]
        UI["Live Monitor / Incidents / Model Lab / Ops"]
    end

    subgraph API["FastAPI Inference Service"]
        WS["WebSocket /ws/stream (Latest-Frame Backpressure)"]
        REST["REST /api/v1/detect & Batch"]
        Pre["Image Validation & Threshold Normalization"]
        Inf["Pluggable Detector (ONNX Runtime / Ultralytics)"]
        Trk["ByteStyleTracker (Kalman + Two-Stage IoU)"]
        Cmp["ComplianceEngine (ROI + Head Association)"]
        Deb["ViolationDebouncer (Temporal Hysteresis + Cooldown)"]
        DB["SQLite WAL Store (Incidents & Zones)"]
        Met["MetricsRegistry (P50/P95/P99, FPS, Prometheus)"]
    end

    Cam --> WS
    Cam --> REST
    WS --> Pre
    REST --> Pre
    Pre --> Inf --> Trk --> Cmp --> Deb
    Deb --> DB
    Deb --> Met
    Deb --> Canvas
    DB --> UI
    Met --> UI
```

## Key Architecture Decisions

### 1. Latest-Frame Backpressure over Polling Intervals
The original client dispatched overlapping `fetch` requests on a fixed interval with zero concurrency control. Stale responses could overwrite newer boxes and saturate the server. HelmetGuard uses a single-in-flight WebSocket loop on the client and a non-blocking lock on the server that drops stale queued frames while incrementing `helmetguard_frames_dropped_total`.

### 2. Three Explicit Compliance Modes
- `multi_class`: Direct detection of `helmet` and `no_helmet` classes.
- `dual_stage`: Combines a `person` detector with a `helmet` detector, associating helmets to each person's upper head region via weighted containment and IoU.
- `helmet_only`: Single-class fallback when only helmet weights exist. Honestly reports helmet detections without fabricating false "no helmet" alarms on empty scenes.

### 3. Temporal Hysteresis Debouncing
Single-frame detector flicker creates unacceptable alarm fatigue. Confirmed incidents require `N` consecutive violation frames (`VIOLATION_CONFIRM_FRAMES`), clear only after `M` consecutive compliant frames (`VIOLATION_CLEAR_FRAMES`), and respect a per-track cooldown (`INCIDENT_COOLDOWN_SECONDS`) before logging another incident.

### 4. Pluggable Inference Abstraction
`DetectorEngine` isolates model execution behind a minimal interface. `build_engine()` prefers ONNX Runtime when exported artifacts exist and falls back to Ultralytics weights without requiring client changes. If neither runtime is installed, `UnavailableEngine` reports `ready=false` transparently rather than emitting mock detections.

### 5. Pure-Logic Verification Boundary
Geometry, label normalization, tracking, debouncing, preprocessing, SQLite persistence, and MLOps analysis scripts avoid hard import-time coupling to heavy ML runtimes so unit and API integration tests run fast in CI.

## Failure Modes & Mitigations

| Failure Mode | Mitigation |
| --- | --- |
| Label mismatch (`motorcycle-helmets` vs `helmet`) | Canonical regex-based `normalize_label()` checks negative tokens before positive ones |
| Threshold scale confusion (`0.75` divided by `100`) | `normalize_threshold()` accepts `[0, 1]` or `[1, 100]` explicitly |
| Empty frame false alarm | Mode-aware `ComplianceEngine` never alerts when no monitored subject is present |
| Duplicate RAF render loops / memory leak | Single managed `requestAnimationFrame` loop with cancellation on unmount |
| Corrupted or oversized image upload | Pillow verification, payload byte cap, and dimension guardrails |
| Incident database flooding | Per-track cooldown plus SQLite WAL mode with thread locking |
