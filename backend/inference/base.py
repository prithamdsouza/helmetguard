"""Abstract base interface for object detection inference engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List

from PIL import Image

from backend.compliance.engine import RawDetection


class DetectorEngine(ABC):
    """Unified interface implemented by PyTorch/Ultralytics and ONNX engines."""

    backend_name: str = "uninitialized"
    model_path: str = ""
    loaded: bool = False

    @property
    @abstractmethod
    def class_names(self) -> Dict[int, str]:
        """Mapping from integer class index to raw model class name."""

    @abstractmethod
    def predict(
        self,
        image: Image.Image,
        conf_threshold: float,
        iou_threshold: float,
    ) -> List[RawDetection]:
        """Run inference on an RGB Pillow image and return pixel-space detections."""

    def warmup(self, input_size: int = 640, runs: int = 2) -> None:
        """Execute dummy forward passes to eliminate cold-start latency spikes."""
        if not self.loaded or runs <= 0:
            return
        dummy = Image.new("RGB", (input_size, input_size), (0, 0, 0))
        for _ in range(runs):
            self.predict(dummy, conf_threshold=0.9, iou_threshold=0.45)


class UnavailableEngine(DetectorEngine):
    """Explicit placeholder engine returned when no ML runtime/weights are available.

    Never fabricates fake detections — health checks accurately report `ready=False`.
    """

    backend_name = "unavailable"
    loaded = False

    def __init__(self, reason: str, model_path: str = "") -> None:
        self.reason = reason
        self.model_path = model_path

    @property
    def class_names(self) -> Dict[int, str]:
        return {}

    def predict(
        self,
        image: Image.Image,
        conf_threshold: float,
        iou_threshold: float,
    ) -> List[RawDetection]:
        raise RuntimeError(self.reason)
