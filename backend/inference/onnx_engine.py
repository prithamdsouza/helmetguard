"""ONNX Runtime inference engine with aspect-preserving letterbox and NMS."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image

from backend.compliance.engine import RawDetection
from backend.inference.base import DetectorEngine
from backend.inference.preprocess import class_aware_nms, letterbox_image, unscale_box

logger = logging.getLogger(__name__)


class OnnxRuntimeEngine(DetectorEngine):
    """Low-latency ONNX Runtime detector supporting CPU and CUDA execution providers."""

    backend_name = "onnxruntime"

    def __init__(
        self,
        model_path: Path,
        device: str = "auto",
        input_size: int = 640,
        class_names: Dict[int, str] | None = None,
    ) -> None:
        import onnxruntime as ort  # Lazy import.

        self.model_path = str(model_path)
        self.input_size = input_size

        available = ort.get_available_providers()
        if device == "cpu":
            providers = ["CPUExecutionProvider"]
        elif device in {"cuda", "gpu"} and "CUDAExecutionProvider" in available:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = [
                p
                for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                if p in available
            ] or available

        self.session = ort.InferenceSession(self.model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.active_providers = self.session.get_providers()

        self._names = self._load_names(model_path, class_names)
        self.loaded = True
        logger.info(
            "Loaded ONNX model",
            extra={
                "extra_fields": {
                    "model_path": self.model_path,
                    "providers": self.active_providers,
                    "classes": self._names,
                }
            },
        )

    def _load_names(
        self, model_path: Path, fallback: Dict[int, str] | None
    ) -> Dict[int, str]:
        if fallback:
            return {int(k): str(v) for k, v in fallback.items()}

        meta = self.session.get_modelmeta().custom_metadata_map or {}
        if "names" in meta:
            raw = meta["names"].replace("'", '"')
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    return {int(k): str(v) for k, v in parsed.items()}
                if isinstance(parsed, list):
                    return {i: str(v) for i, v in enumerate(parsed)}
            except json.JSONDecodeError:
                pass

        sidecar = model_path.with_suffix(".labels.json")
        if sidecar.exists():
            parsed = json.loads(sidecar.read_text(encoding="utf-8"))
            if isinstance(parsed, list):
                return {i: str(v) for i, v in enumerate(parsed)}
            if isinstance(parsed, dict):
                return {int(k): str(v) for k, v in parsed.items()}

        return {0: "helmet"}

    @property
    def class_names(self) -> Dict[int, str]:
        return dict(self._names)

    def predict(
        self,
        image: Image.Image,
        conf_threshold: float,
        iou_threshold: float,
    ) -> List[RawDetection]:
        orig_w, orig_h = image.size
        canvas, scale, pad_x, pad_y = letterbox_image(image, self.input_size)
        arr = np.asarray(canvas, dtype=np.float32) / 255.0
        blob = np.transpose(arr, (2, 0, 1))[np.newaxis, ...]

        outputs = self.session.run([self.output_name], {self.input_name: blob})[0]
        preds = np.squeeze(outputs, axis=0)
        # Anchor-free YOLO exports produce (4 + num_classes, num_anchors); transpose to (N, C).
        if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
            preds = preds.T

        if preds.ndim != 2 or preds.shape[1] < 5:
            return []

        boxes_xywh = preds[:, :4]
        scores_matrix = preds[:, 4:]
        class_ids = np.argmax(scores_matrix, axis=1)
        confidences = np.max(scores_matrix, axis=1)

        mask = confidences >= conf_threshold
        boxes_xywh = boxes_xywh[mask]
        class_ids = class_ids[mask]
        confidences = confidences[mask]

        raw_detections: List[RawDetection] = []
        for (cx, cy, w, h), cls_id, conf in zip(boxes_xywh, class_ids, confidences):
            x1 = float(cx - w * 0.5)
            y1 = float(cy - h * 0.5)
            x2 = float(cx + w * 0.5)
            y2 = float(cy + h * 0.5)
            ox1, oy1, ox2, oy2 = unscale_box(
                x1, y1, x2, y2, scale, pad_x, pad_y, orig_w, orig_h
            )
            cls_int = int(cls_id)
            raw_detections.append(
                RawDetection(
                    x1=ox1,
                    y1=oy1,
                    x2=ox2,
                    y2=oy2,
                    confidence=float(conf),
                    class_id=cls_int,
                    raw_label=self._names.get(cls_int, str(cls_int)),
                )
            )

        return class_aware_nms(raw_detections, iou_threshold=iou_threshold)
