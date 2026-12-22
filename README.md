# HelmetGuard — Real-Time PPE Compliance & Safety Telemetry Platform

HelmetGuard upgrades a basic webcam helmet detector prototype into an end-to-end computer vision and MLOps system built for real-world engineering rigor: a modular FastAPI inference and WebSocket streaming service, multi-object tracking with Kalman smoothing, ROI polygon zone enforcement, temporal violation debouncing, SQLite incident persistence, Prometheus-style telemetry, an automated training/evaluation/ONNX export suite, and a redesigned industrial operations console.

## What Was Engineered (From Prototype to Production)

| Area | Original Prototype | HelmetGuard |
| --- | --- | --- |
| **Inference API** | Single-file Flask dev server (`debug=True`) | Modular FastAPI service with REST, batch inference, and backpressure-controlled WebSocket streaming |
| **Bug Fixes** | `helmet` vs `motorcycle-helmets` mismatch; `0.75 / 100` threshold bug; overlapping polling; leaked RAF loops | Canonical label normalization, scale-safe threshold parsing, single-in-flight WS pump, clean canvas render loop |
| **Compliance Logic** | Binary check causing false alarms on empty frames | Three honest modes (`multi_class`, `dual_stage` person-to-head association, `helmet_only`) |
| **Tracking & Alerts** | Stateless per-frame boxes, constant beeping | Two-stage ByteTrack-inspired Kalman + IoU tracker with N-frame hysteresis debouncing & cooldown |
| **Spatial Enforcement** | Full-frame only | Interactive normalized polygon ROI zones persisted in SQLite |
| **Observability** | `print()` statements | Structured JSON logging, `/health`, `/ready`, `/api/v1/telemetry`, and Prometheus `/metrics` (p50/p95/p99, FPS, drops) |
| **MLOps Pipeline** | Unreproducible desktop script | `prepare_data`, `train`, `evaluate` (PR/F1 sweep & ECE calibration), `export` (ONNX + INT8 + parity), `benchmark`, `analyze_baseline` |
| **Frontend Console** | Generic starter template, unused stats component | Industrial safety telemetry console: Live Monitor, Incident Ledger (CSV/JSON export), Model Lab (real training curves), System Ops |
| **Quality & Ops** | Zero tests, no Docker, no CI | Unit + FastAPI integration test suite, multi-stage Dockerfiles, Compose stack, GitHub Actions CI, Model Card & ADR docs |

## Baseline Audit (Verified Real Artifacts)

Running `python -m ml.analyze_baseline` parses the repository's actual training logs (`runs/detect/train/results.csv`, `args.yaml`, and `confusion_matrix.png`) into `data/baseline_report.json`:

- **Model artifact**: `best.pt` (`5.96 MB`), single class (`motorcycle-helmets`), `640px` input, `50` epochs
- **Peak validation metrics**: `mAP@50` `0.9529` (epoch `13`), `mAP@50-95` `0.7890` (epoch `36`), `F1` `0.9301` (epoch `43`)
- **Confusion matrix (`41` val instances)**: `40` TP, `9` FP (background), `1` FN → Precision `81.63%`, Recall `97.56%`, F1 `88.89%`
- **Key diagnosis**: `val/cls_loss` bottoms out at epoch `31` (`0.5695`) and diverges to a `2.66×` val/train ratio by epoch `50`; visual inspection of `val_batch0_pred.jpg` confirms stock product-photo domain bias. See [docs/MODEL_CARD.md](docs/MODEL_CARD.md) for full details.

## Quickstart

### Local Development

1. **Backend API**
   ```bash
   python -m venv .venv
   # Activate venv, then install full inference dependencies:
   pip install -r backend/requirements.txt
   uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
   ```
   Interactive API docs are available at `http://localhost:8000/docs`.

2. **Frontend Console**
   ```bash
   npm install
   npm run dev
   ```
   Open `http://localhost:3000`.

### Docker Compose

```bash
docker compose up --build
```

## MLOps Workflow

```bash
# Audit and regenerate baseline metrics JSON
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
| `/health` / `/ready` | `GET` | Liveness & readiness probes with backend and mode details |
| `/metrics` | `GET` | Prometheus text exposition (FPS, latency quantiles, drops, violations) |
| `/api/v1/telemetry` | `GET` | JSON snapshot of rolling runtime telemetry |
| `/api/v1/model-info` | `GET` | Model metadata, config, baseline audit, and benchmark reports |
| `/api/v1/detect` | `POST` | Single-frame detection, tracking, compliance evaluation, latency breakdown |
| `/api/v1/detect/batch` | `POST` | Multi-frame batch inference endpoint |
| `/ws/stream` | `WS` | Real-time video stream with latest-frame backpressure and live threshold updates |
| `/api/v1/incidents` | `GET` | Filterable violation ledger (severity, acknowledged, pagination) |
| `/api/v1/incidents/{id}` | `PATCH` | Acknowledge/reopen incident with operator notes |
| `/api/v1/incidents/export` | `GET` | Export incidents as CSV or JSON |
| `/api/v1/zones` | `GET` / `POST` | List or upsert normalized polygon ROI safety zones |
| `/api/v1/zones/{id}` | `DELETE` | Delete a safety zone |

## Testing

```bash
# Lightweight install for unit and API integration tests
pip install -r backend/requirements-lite.txt -r backend/requirements-dev.txt
pytest -v

# Frontend typecheck and production build
npx tsc --noEmit
npm run build
```

## Documentation
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — System design, data flow diagram, ADRs, and failure-mode mitigations
- [docs/MODEL_CARD.md](docs/MODEL_CARD.md) — Honest baseline evaluation, confusion matrix audit, and retraining plan
