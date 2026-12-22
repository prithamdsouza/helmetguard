# HelmetGuard — Real-Time PPE Compliance & Optical Safety Console

HelmetGuard transforms a single-class webcam helmet detector prototype into an end-to-end computer vision and MLOps platform: a modular FastAPI inference and WebSocket streaming backend, ByteTrack-style multi-object tracking with Kalman smoothing, polygon ROI zone enforcement, temporal violation debouncing, SQLite incident persistence, Prometheus-style telemetry, an automated training/evaluation/ONNX export suite, and a daylight Swiss optical safety console.

## Prototype vs. HelmetGuard

| Area | Original Prototype | HelmetGuard |
| --- | --- | --- |
| **Inference API** | Single-file Flask dev server (`debug=True`) | Modular FastAPI service with REST, batch inference, and backpressure-controlled WebSocket streaming |
| **Critical Bug Fixes** | `helmet` vs. `motorcycle-helmets` label mismatch; `0.75 / 100` threshold scaling bug; overlapping polling requests; leaked `requestAnimationFrame` loops | Canonical regex label normalization, scale-safe threshold parsing (`[0, 1]` or `[1, 100]`), single-in-flight WebSocket pump, single managed canvas render loop |
| **Compliance Logic** | Binary check triggering constant false alarms on empty frames | Three explicit modes: `multi_class`, `dual_stage` (person-to-head spatial association), and `helmet_only` |
| **Tracking & Alerts** | Stateless per-frame boxes, continuous beeping | Two-stage ByteTrack-inspired Kalman + IoU tracker with N-frame hysteresis debouncing and per-track cooldown |
| **Spatial Enforcement** | Full-frame only | Interactive normalized polygon ROI safety zones persisted in SQLite |
| **Observability** | `print()` statements | Structured JSON logging, `/health`, `/ready`, `/api/v1/telemetry`, and Prometheus `/metrics` (p50/p95/p99 latency, FPS, dropped frames) |
| **MLOps Pipeline** | Unreproducible local desktop training script | `analyze_baseline`, `prepare_data`, `train`, `evaluate` (PR/F1 sweep & ECE calibration), `export` (ONNX + INT8 + parity), and `benchmark` |
| **Frontend Console** | Generic starter template with unused stats component | Daylight Swiss optical safety console: **Monitor**, **Incidents**, **Model Lab**, and **Pipeline & Ops** |
| **Quality & Ops** | No tests, no Docker, no CI | Unit and FastAPI integration test suite (`31` tests), multi-stage Dockerfiles, Compose stack, GitHub Actions CI, architecture ADR, and Model Card |

## Frontend Console Overview

Built with a light porcelain card aesthetic, vermilion safety accents, Instrument Sans / Instrument Serif / JetBrains Mono typography, and a single-row segmented pill navigation bar:

- **Monitor**: Precision darkroom optical viewfinder with floating glass instrument dock, three source modes (**Baseline Audit** showing real validation artifacts, **Live Camera** WebSocket streaming with single-in-flight backpressure, and **Upload Frame** REST inference), compliance ring KPI card, confidence and NMS IoU calibration sliders, interactive polygon ROI zone drawing, proportional per-stage latency ribbon (`Preprocess` / `Inference` / `Tracking` / `Compliance`), and a quick artifact switcher.
- **Incidents**: Searchable, filterable SQLite violation ledger (by severity, status, zone, camera, note, or ID) with a slide-in detail drawer for operator notes and acknowledgement, plus one-click CSV and JSON export.
- **Model Lab**: Verified diagnostics parsed from real training artifacts (`data/baseline_report.json` and `public/artifacts/`), featuring an interactive epoch-window scrubber, Recharts learning and overfitting curves, confusion matrix breakdown, audited engineering findings, and a browsable artifact gallery (Validation Mosaic, Confusion Matrix, PR Curve, F1 vs. Confidence, Label Distribution).
- **Pipeline & Ops**: Four-stage visual pipeline diagram, endpoint configuration with live ping, rolling FPS and p50/p95/p99 latency readouts, inline Prometheus `/metrics` inspector, and a copyable MLOps command palette.

## Repository Structure

```text
helmetguard/
├── app/                      # Next.js App Router entry, layout, and daylight Swiss design tokens
├── backend/
│   ├── compliance/           # Pure geometry, canonical label normalization, debouncer, compliance engine
│   ├── inference/            # DetectorEngine interface, Ultralytics & ONNX Runtime backends, preprocessing
│   ├── metrics/              # Rolling-window FPS, latency quantiles, and Prometheus text renderer
│   ├── storage/              # Thread-safe SQLite WAL store for incidents and ROI zones
│   ├── tracking/             # Alpha-beta Kalman box filter and ByteTrack-style two-stage tracker
│   ├── config.py             # Environment-driven Settings dataclass
│   ├── logging_config.py     # Structured single-line JSON log formatter
│   ├── main.py               # FastAPI app, REST endpoints, WebSocket /ws/stream, lifespan setup
│   ├── schemas.py            # Pydantic request/response contracts
│   ├── requirements.txt      # Full inference runtime dependencies
│   ├── requirements-lite.txt # Lightweight API-only dependencies (tests & console preview)
│   └── requirements-dev.txt  # Test and lint tooling
├── components/               # LiveMonitor, IncidentsView, ModelLab, SystemOps, and UI primitives
├── data/                     # Generated baseline_report.json (runtime SQLite DB is gitignored)
├── docs/
│   ├── ARCHITECTURE.md       # System diagram, ADRs, configuration, and failure-mode mitigations
│   └── MODEL_CARD.md         # Verified baseline metrics, confusion matrix audit, and retraining plan
├── lib/                      # Typed API client, WebSocket URL helper, and shared TypeScript types
├── ml/
│   ├── configs/              # Multi-class reproducible training recipe (helmet_multi.yaml)
│   ├── analyze_baseline.py   # Parses runs/detect/train/ artifacts into data/baseline_report.json
│   ├── prepare_data.py       # Annotation validation, SHA-256 deduplication, stratified splitting
│   ├── train.py              # Reproducible training CLI with experiment manifest output
│   ├── evaluate.py           # Per-class AP, PR/F1 threshold sweep, ECE calibration, size buckets
│   ├── export.py             # ONNX + dynamic INT8 export with parity check
│   └── benchmark.py          # Warmed-up latency percentiles and throughput harness
├── public/artifacts/         # Staged baseline training plots served directly to Model Lab
├── runs/detect/train/        # Original training run logs, plots, and best.pt weights
├── tests/                    # Pure-logic unit tests and FastAPI integration tests
├── Dockerfile.backend
├── Dockerfile.frontend
├── docker-compose.yml
└── Makefile
```

## Baseline Audit (Verified Real Artifacts)

Running `python -m ml.analyze_baseline` parses `runs/detect/train/results.csv`, `args.yaml`, and `confusion_matrix.png` into `data/baseline_report.json`:

- **Model artifact**: `best.pt` (`5.96 MB`), single class (`motorcycle-helmets`), `640px` input, `50` epochs, batch size `8`, close-mosaic at epoch `40`, total train time `338.12s`
- **Peak validation metrics**: `mAP@50` `0.9529` (epoch `13`), `mAP@50-95` `0.7890` (epoch `36`), `F1` `0.9301` (epoch `43`)
- **Confusion matrix (`41` val instances)**: `40` TP, `9` FP (background), `1` FN → Precision `81.63%`, Recall `97.56%`, F1 `88.89%`
- **Key diagnosis**: `val/cls_loss` bottoms out at epoch `31` (`0.5695`) and diverges to a `2.66×` val/train ratio by epoch `50` (`0.7865` vs. `0.2958`); visual inspection of `val_batch0_pred.jpg` confirms stock product-photo domain bias. See [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

## Quickstart

### Local Development

1. **Backend API**
   ```bash
   python -m venv .venv
   # Activate venv, then install full inference dependencies for live detection:
   pip install -r backend/requirements.txt
   uvicorn backend.main:app --host 127.0.0.1 --port 8000
   ```
   > **Lightweight preview mode**: If you install only `backend/requirements-lite.txt`, the API starts cleanly for health checks, incident/zone management, telemetry, and Model Lab inspection, and honestly reports `status: "degraded"` / `ready: false` until `ultralytics` or `onnxruntime` is installed. Never emits mock detections.

   Interactive OpenAPI documentation is served at `http://127.0.0.1:8000/docs`.

2. **Frontend Console**
   ```bash
   npm install
   npm run dev
   ```
   Open `http://localhost:3000` (if port `3000` is occupied, start with `npm run dev -- -p 3001` or `npm run start -- -p 3001` — default CORS allows both `3000` and `3001` on `localhost` and `127.0.0.1`).

### Docker Compose

```bash
docker compose up --build
```

## MLOps Workflow

```bash
# Fetch the active multi-class helmet vs. bare-face runtime model
python -m ml.download_model

# Audit and regenerate verified baseline report JSON
python -m ml.analyze_baseline

# Validate annotations, deduplicate by SHA-256, and build stratified splits
python -m ml.prepare_data --images-dir <imgs> --labels-dir <lbls> --split-out data/helmet_multi

# Train multi-class detector (helmet, no_helmet, person)
python -m ml.train --config ml/configs/helmet_multi.yaml --data data/helmet_multi/data.yaml

# Evaluate per-class AP and metrics
python -m ml.evaluate --weights <best.pt> --data data/helmet_multi/data.yaml

# Export ONNX + dynamic INT8 quantized model and run parity check
python -m ml.export --weights runs/detect/train/weights/best.pt --int8

# Benchmark latency percentiles (p50 / p95 / p99) and throughput (FPS)
python -m ml.benchmark --device cpu
```

## API Surface

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/health` / `/ready` | `GET` | Liveness & readiness probes with backend, model mode, and diagnostic notes |
| `/metrics` | `GET` | Prometheus text exposition (FPS, latency quantiles, drops, violations) |
| `/api/v1/telemetry` | `GET` | JSON snapshot of rolling runtime telemetry |
| `/api/v1/model-info` | `GET` | Model metadata, runtime thresholds, baseline audit, and benchmark reports |
| `/api/v1/session/reset` | `POST` | Reset tracker IDs and temporal debouncer state |
| `/api/v1/detect` | `POST` | Single-frame detection, tracking, compliance evaluation, and stage latency breakdown |
| `/api/v1/detect/batch` | `POST` | Multi-frame batch inference endpoint |
| `/detect` | `POST` | Backward-compatible legacy detection route |
| `/ws/stream` | `WS` | Real-time video stream with latest-frame backpressure and live threshold updates |
| `/api/v1/incidents` | `GET` | Filterable violation ledger (severity, acknowledged, zone, pagination) |
| `/api/v1/incidents/{id}` | `PATCH` | Acknowledge or reopen an incident with operator notes |
| `/api/v1/incidents/export` | `GET` | Export incidents as CSV or JSON |
| `/api/v1/zones` | `GET` / `POST` | List or upsert normalized polygon ROI safety zones |
| `/api/v1/zones/{id}` | `DELETE` | Delete a safety zone |

## Environment Configuration

Key variables read by `backend/config.py` (all have safe defaults):

| Variable | Default | Description |
| --- | --- | --- |
| `INFERENCE_BACKEND` | `auto` | `auto` (prefers ONNX if exported, else Ultralytics), `onnx`, or `ultralytics` |
| `MODEL_MODE` | `auto` | `auto`, `multi_class`, `dual_stage`, or `helmet_only` |
| `MODEL_PATH` | `models/helmet_face_11s.pt` (fallback: `runs/detect/train/weights/best.pt`) | Active weights path (multi-class `helmet` / `face` model auto-selected when downloaded) |
| `ONNX_MODEL_PATH` | `artifacts/helmet_best.onnx` | Path to exported ONNX graph |
| `PERSON_MODEL_PATH` | `""` | Optional secondary person detector weights for `dual_stage` mode |
| `CONF_THRESHOLD` / `IOU_THRESHOLD` | `0.55` / `0.45` | Default detection and NMS thresholds |
| `TRACK_MIN_HITS` | `1` | Minimum hits before emitting a new track (keeps single-image uploads responsive) |
| `VIOLATION_CONFIRM_FRAMES` | `4` | Consecutive violation frames required before confirming an alert |
| `VIOLATION_CLEAR_FRAMES` | `3` | Consecutive compliant frames required to clear a confirmed violation |
| `INCIDENT_COOLDOWN_SECONDS` | `15.0` | Per-track cooldown between persisted incidents |
| `CORS_ORIGINS` | `localhost` & `127.0.0.1` on ports `3000`, `3001` | Comma-separated allowed browser origins |
| `DB_PATH` | `data/helmetguard.db` | SQLite WAL database path |

## Testing & Verification

```bash
# Lightweight install for unit and API integration tests
pip install -r backend/requirements-lite.txt -r backend/requirements-dev.txt
pytest -v

# Frontend typecheck and production build
npx tsc --noEmit
npm run build
```

Verified locally:
- `pytest`: **31 passed** across geometry, compliance, debouncer, tracker, preprocessing, storage/ML, and FastAPI integration tests.
- `npx tsc --noEmit` and `npm run build`: clean production build with strict TypeScript checking enabled (no `ignoreBuildErrors`).

## Documentation
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — System design, data flow diagram, ADRs, configuration matrix, and failure-mode mitigations
- [docs/MODEL_CARD.md](docs/MODEL_CARD.md) — Verified baseline evaluation, confusion matrix audit, known limitations, and retraining roadmap
