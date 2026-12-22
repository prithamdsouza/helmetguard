"""PyTorch/Ultralytics detector backend supporting single-model and dual-model modes."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

from PIL import Image

from backend.compliance.engine import RawDetection
from backend.inference.base import DetectorEngine

logger = logging.getLogger(__name__)


class UltralyticsEngine(DetectorEngine):
    """Runs YOLO object detection weights with optional secondary person detector."""

    backend_name = "ultralytics"

    def __init__(
        self,
        model_path: Path,
        person_model_path: str = "",
        device: str = "auto",
        input_size: int = 640,
    ) -> None:
        from ultralytics import YOLO  # Lazy import so lightweight tests run without torch.

        self.model_path = str(model_path)
        self.input_size = input_size
        self.device = None if device == "auto" else device
        self.model = YOLO(self.model_path)
        self._names: Dict[int, str] = {int(k): str(v) for k, v in self.model.names.items()}

        self.person_model: Optional[object] = None
        if person_model_path and Path(person_model_path).exists():
            self.person_model = YOLO(person_model_path)
            # Reserve an explicit non-colliding ID for secondary person detections.
            self._person_cls_id = max(self._names.keys(), default=-1) + 1
            self._names[self._person_cls_id] = "person"
            logger.info(
                "Loaded dual-stage person detector",
                extra={"extra_fields": {"person_model_path": person_model_path}},
            )
        else:
            self._person_cls_id = -1

        self.loaded = True

    @property
    def class_names(self) -> Dict[int, str]:
        return dict(self._names)

    def predict(
        self,
        image: Image.Image,
        conf_threshold: float,
        iou_threshold: float,
    ) -> List[RawDetection]:
        kwargs = {
            "conf": conf_threshold,
            "iou": iou_threshold,
            "imgsz": self.input_size,
            "verbose": False,
        }
        if self.device is not None:
            kwargs["device"] = self.device

        detections: List[RawDetection] = []
        results = self.model.predict(source=image, **kwargs)
        for res in results:
            if res.boxes is None:
                continue
            for box in res.boxes:
                x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                raw_label = self._names.get(cls_id, str(cls_id))
                detections.append(
                    RawDetection(
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        confidence=conf,
                        class_id=cls_id,
                        raw_label=raw_label,
                    )
                )

        if self.person_model is not None:
            p_results = self.person_model.predict(source=image, classes=[0], **kwargs)
            for res in p_results:
                if res.boxes is None:
                    continue
                for box in res.boxes:
                    x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
                    conf = float(box.conf[0])
                    detections.append(
                        RawDetection(
                            x1=x1,
                            y1=y1,
                            x2=x2,
                            y2=y2,
                            confidence=conf,
                            class_id=self._person_cls_id,
                            raw_label="person",
                        )
                    )

        return detections
