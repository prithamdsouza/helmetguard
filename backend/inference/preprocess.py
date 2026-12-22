"""Safe image decoding, threshold normalization, letterboxing, and NMS utilities."""

from __future__ import annotations

from io import BytesIO
from typing import List, Sequence, Tuple

from PIL import Image, UnidentifiedImageError

from backend.compliance.engine import RawDetection
from backend.compliance.geometry import compute_iou


class ImageValidationError(ValueError):
    """Raised when an uploaded frame violates format or dimension limits."""


def normalize_threshold(raw_value: float | str | None, default: float = 0.55) -> float:
    """Normalize confidence/IoU threshold accepting either [0, 1] or [1, 100] scale.

    Fixes the original Flask bug where passing the default `0.75` and dividing
    by `100` silently reduced the threshold to `0.0075`.
    """
    if raw_value is None or raw_value == "":
        return max(0.0, min(1.0, float(default)))
    try:
        value = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid threshold value: {raw_value!r}") from exc

    if value < 0.0:
        raise ValueError("Threshold cannot be negative.")
    if value > 1.0:
        if value <= 100.0:
            value = value / 100.0
        else:
            raise ValueError("Threshold must be between 0-1 or 0-100.")
    return max(0.01, min(0.99, value))


def decode_image_bytes(
    data: bytes,
    max_bytes: int = 12 * 1024 * 1024,
    max_dimension: int = 4096,
) -> Image.Image:
    """Decode raw image bytes safely into an RGB Pillow Image with guardrails."""
    if not data:
        raise ImageValidationError("Empty image payload.")
    if len(data) > max_bytes:
        raise ImageValidationError(
            f"Image payload exceeds limit ({len(data)} > {max_bytes} bytes)."
        )
    try:
        img = Image.open(BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise ImageValidationError("Unsupported or corrupted image payload.") from exc

    width, height = img.size
    if width < 1 or height < 1:
        raise ImageValidationError("Image has invalid dimensions.")
    if width > max_dimension or height > max_dimension:
        raise ImageValidationError(
            f"Image dimensions ({width}x{height}) exceed max allowed ({max_dimension}px)."
        )

    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def compute_letterbox_params(
    src_width: int, src_height: int, target_size: int
) -> Tuple[float, int, int, int, int]:
    """Compute aspect-preserving scale and symmetric padding for square letterbox."""
    scale = min(target_size / max(1, src_width), target_size / max(1, src_height))
    new_w = max(1, int(round(src_width * scale)))
    new_h = max(1, int(round(src_height * scale)))
    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2
    return scale, new_w, new_h, pad_x, pad_y


def letterbox_image(image: Image.Image, target_size: int = 640) -> Tuple[Image.Image, float, int, int]:
    """Resize RGB image with aspect-preserving gray padding to (target_size, target_size)."""
    src_w, src_h = image.size
    scale, new_w, new_h, pad_x, pad_y = compute_letterbox_params(src_w, src_h, target_size)
    resized = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (target_size, target_size), (114, 114, 114))
    canvas.paste(resized, (pad_x, pad_y))
    return canvas, scale, pad_x, pad_y


def unscale_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    scale: float,
    pad_x: int,
    pad_y: int,
    orig_w: int,
    orig_h: int,
) -> Tuple[float, float, float, float]:
    """Map letterbox-space coordinates back to original image pixel bounds."""
    safe_scale = max(1e-6, scale)
    ox1 = max(0.0, min(float(orig_w), (x1 - pad_x) / safe_scale))
    oy1 = max(0.0, min(float(orig_h), (y1 - pad_y) / safe_scale))
    ox2 = max(0.0, min(float(orig_w), (x2 - pad_x) / safe_scale))
    oy2 = max(0.0, min(float(orig_h), (y2 - pad_y) / safe_scale))
    return ox1, oy1, max(ox1, ox2), max(oy1, oy2)


def class_aware_nms(
    detections: Sequence[RawDetection],
    iou_threshold: float = 0.45,
    max_detections: int = 300,
) -> List[RawDetection]:
    """Pure-Python class-aware Non-Maximum Suppression."""
    if not detections:
        return []

    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: List[RawDetection] = []
    for candidate in ordered:
        suppress = False
        for existing in kept:
            if existing.class_id == candidate.class_id:
                if compute_iou(existing.box, candidate.box) >= iou_threshold:
                    suppress = True
                    break
        if not suppress:
            kept.append(candidate)
            if len(kept) >= max_detections:
                break
    return kept
