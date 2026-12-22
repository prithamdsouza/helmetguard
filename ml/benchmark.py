"""Latency and throughput benchmark harness comparing PyTorch and ONNX Runtime."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Dict, List

from PIL import Image

from backend.inference.base import DetectorEngine
from backend.metrics.registry import _percentile


def benchmark_engine(
    engine: DetectorEngine,
    input_size: int = 640,
    warmup: int = 5,
    iterations: int = 30,
) -> Dict[str, object]:
    """Measure warmed-up inference latency percentiles and sustained FPS."""
    sample = Image.new("RGB", (input_size, input_size), (120, 130, 140))
    for _ in range(warmup):
        engine.predict(sample, conf_threshold=0.5, iou_threshold=0.45)

    timings_ms: List[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        engine.predict(sample, conf_threshold=0.5, iou_threshold=0.45)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

    ordered = sorted(timings_ms)
    mean_ms = sum(ordered) / len(ordered)
    size_mb = (
        round(Path(engine.model_path).stat().st_size / (1024 * 1024), 2)
        if engine.model_path and Path(engine.model_path).exists()
        else None
    )

    return {
        "backend": engine.backend_name,
        "model_path": engine.model_path,
        "model_size_mb": size_mb,
        "input_size": input_size,
        "warmup_runs": warmup,
        "timed_runs": iterations,
        "latency_mean_ms": round(mean_ms, 2),
        "latency_p50_ms": round(_percentile(ordered, 50.0), 2),
        "latency_p95_ms": round(_percentile(ordered, 95.0), 2),
        "latency_p99_ms": round(_percentile(ordered, 99.0), 2),
        "throughput_fps": round(1000.0 / max(1e-3, mean_ms), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark PyTorch vs ONNX inference latency.")
    parser.add_argument("--pt-weights", type=Path, default=Path("runs/detect/train/weights/best.pt"))
    parser.add_argument("--onnx-weights", type=Path, default=Path("artifacts/helmet_best.onnx"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output", type=Path, default=Path("data/benchmark_report.json"))
    args = parser.parse_args()

    results: List[Dict[str, object]] = []

    if args.pt_weights.exists():
        from backend.inference.ultralytics_engine import UltralyticsEngine

        pt_engine = UltralyticsEngine(args.pt_weights, device=args.device, input_size=args.imgsz)
        results.append(benchmark_engine(pt_engine, args.imgsz, args.warmup, args.runs))

    if args.onnx_weights.exists():
        from backend.inference.onnx_engine import OnnxRuntimeEngine

        ort_engine = OnnxRuntimeEngine(args.onnx_weights, device=args.device, input_size=args.imgsz)
        results.append(benchmark_engine(ort_engine, args.imgsz, args.warmup, args.runs))

    report = {
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "device": args.device,
        },
        "benchmarks": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
