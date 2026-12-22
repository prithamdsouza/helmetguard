"""Regression tests for threshold normalization, image guards, letterbox, and NMS."""

from __future__ import annotations

import io
import unittest

from PIL import Image

from backend.compliance.engine import RawDetection
from backend.inference.preprocess import (
    ImageValidationError,
    class_aware_nms,
    decode_image_bytes,
    letterbox_image,
    normalize_threshold,
    unscale_box,
)


class PreprocessTests(unittest.TestCase):
    def test_threshold_normalization_fixes_legacy_division_bug(self) -> None:
        # Previously 0.75 was unconditionally divided by 100 -> 0.0075!
        self.assertAlmostEqual(normalize_threshold(0.75), 0.75)
        self.assertAlmostEqual(normalize_threshold("0.60"), 0.60)
        self.assertAlmostEqual(normalize_threshold(75), 0.75)
        self.assertAlmostEqual(normalize_threshold("55"), 0.55)
        self.assertAlmostEqual(normalize_threshold(None, default=0.5), 0.5)

    def test_threshold_rejects_out_of_range(self) -> None:
        with self.assertRaises(ValueError):
            normalize_threshold(-0.1)
        with self.assertRaises(ValueError):
            normalize_threshold(150)

    def test_decode_valid_and_invalid_image_bytes(self) -> None:
        buf = io.BytesIO()
        Image.new("RGB", (64, 48), (10, 20, 30)).save(buf, format="JPEG")
        decoded = decode_image_bytes(buf.getvalue())
        self.assertEqual(decoded.size, (64, 48))

        with self.assertRaises(ImageValidationError):
            decode_image_bytes(b"not-an-image")
        with self.assertRaises(ImageValidationError):
            decode_image_bytes(b"")

    def test_letterbox_and_unscale_round_trip(self) -> None:
        img = Image.new("RGB", (800, 400), (0, 0, 0))
        canvas, scale, pad_x, pad_y = letterbox_image(img, target_size=640)
        self.assertEqual(canvas.size, (640, 640))
        # Center of padded image should map back to (400, 200)
        ox1, oy1, ox2, oy2 = unscale_box(160, 240, 480, 400, scale, pad_x, pad_y, 800, 400)
        self.assertAlmostEqual(ox1, 200.0, places=1)
        self.assertAlmostEqual(ox2, 600.0, places=1)
        self.assertAlmostEqual(oy1, 100.0, places=1)
        self.assertAlmostEqual(oy2, 300.0, places=1)

    def test_class_aware_nms(self) -> None:
        dets = [
            RawDetection(10, 10, 100, 100, 0.95, 0, "helmet"),
            RawDetection(12, 12, 98, 98, 0.80, 0, "helmet"),
            RawDetection(12, 12, 98, 98, 0.85, 1, "no_helmet"),
        ]
        kept = class_aware_nms(dets, iou_threshold=0.5)
        self.assertEqual(len(kept), 2)
        self.assertEqual({d.class_id for d in kept}, {0, 1})


if __name__ == "__main__":
    unittest.main()
