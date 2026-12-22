"""Export trained weights to ONNX with optional INT8 quantization and parity verification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict


def export_to_onnx(
    weights: Path,
    output_dir: Path,
    imgsz: int = 640,
    quantize_int8: bool = False,
    verify_parity: bool = True,
) -> Dict[str, object]:
    """Export model weights to ONNX, write label sidecar, and optionally quantize."""
    from ultralytics import YOLO

    output_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights))
    exported_path = Path(
        model.export(format="onnx", imgsz=imgsz, simplify=True, dynamic=False, opset=17)
    )
    target_onnx = output_dir / "helmet_best.onnx"
    if exported_path.resolve() != target_onnx.resolve():
        target_onnx.write_bytes(exported_path.read_bytes())

    labels_path = target_onnx.with_suffix(".labels.json")
    labels_path.write_text(
        json.dumps({int(k): str(v) for k, v in model.names.items()}, indent=2),
        encoding="utf-8",
    )

    summary: Dict[str, object] = {
        "source_weights": str(weights),
        "source_size_mb": round(weights.stat().st_size / (1024 * 1024), 2),
        "onnx_path": str(target_onnx),
        "onnx_size_mb": round(target_onnx.stat().st_size / (1024 * 1024), 2),
        "labels_path": str(labels_path),
    }

    if quantize_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        int8_path = output_dir / "helmet_best_int8.onnx"
        quantize_dynamic(
            model_input=str(target_onnx),
            model_output=str(int8_path),
            weight_type=QuantType.QUInt8,
        )
        summary["int8_onnx_path"] = str(int8_path)
        summary["int8_size_mb"] = round(int8_path.stat().st_size / (1024 * 1024), 2)
        summary["compression_ratio"] = round(
            float(summary["onnx_size_mb"]) / max(1e-6, float(summary["int8_size_mb"])), 2
        )

    if verify_parity:
        import numpy as np
        import onnxruntime as ort
        from PIL import Image

        from backend.inference.onnx_engine import OnnxRuntimeEngine
        from backend.inference.ultralytics_engine import UltralyticsEngine

        dummy = Image.fromarray(np.full((imgsz, imgsz, 3), 127, dtype=np.uint8))
        pt_engine = UltralyticsEngine(weights, input_size=imgsz)
        ort_engine = OnnxRuntimeEngine(target_onnx, device="cpu", input_size=imgsz)
        pt_dets = pt_engine.predict(dummy, conf_threshold=0.25, iou_threshold=0.45)
        ort_dets = ort_engine.predict(dummy, conf_threshold=0.25, iou_threshold=0.45)
        summary["parity_check"] = {
            "providers": ort.get_available_providers(),
            "pytorch_detections": len(pt_dets),
            "onnx_detections": len(ort_dets),
            "count_match": len(pt_dets) == len(ort_dets),
        }

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Export HelmetGuard model to ONNX.")
    parser.add_argument("--weights", type=Path, default=Path("runs/detect/train/weights/best.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--int8", action="store_true", help="Also emit dynamic INT8 ONNX model.")
    parser.add_argument("--skip-parity", action="store_true")
    args = parser.parse_args()

    result = export_to_onnx(
        args.weights,
        args.output_dir,
        imgsz=args.imgsz,
        quantize_int8=args.int8,
        verify_parity=not args.skip_parity,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
