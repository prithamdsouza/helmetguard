"""Unit tests for the ByteTrack-inspired Kalman + IoU tracker."""

from __future__ import annotations

import unittest

from backend.compliance.engine import RawDetection
from backend.tracking.tracker import ByteStyleTracker


class TrackerTests(unittest.TestCase):
    def test_preserves_track_id_across_small_motion(self) -> None:
        tracker = ByteStyleTracker(high_thresh=0.5, low_thresh=0.15, match_iou=0.25, max_age=5)
        f1 = tracker.update([RawDetection(100, 100, 160, 180, 0.9, 0, "helmet")])
        f2 = tracker.update([RawDetection(108, 102, 168, 182, 0.88, 0, "helmet")])
        f3 = tracker.update([RawDetection(115, 105, 175, 185, 0.85, 0, "helmet")])
        self.assertEqual(len({f1[0].track_id, f2[0].track_id, f3[0].track_id}), 1)

    def test_stage_two_recovers_low_confidence_detection(self) -> None:
        tracker = ByteStyleTracker(high_thresh=0.5, low_thresh=0.15, match_iou=0.25, max_age=5)
        f1 = tracker.update([RawDetection(50, 50, 150, 150, 0.92, 0, "helmet")])
        # Drops below high threshold during momentary blur.
        f2 = tracker.update([RawDetection(54, 52, 154, 152, 0.22, 0, "helmet")])
        f3 = tracker.update([RawDetection(58, 54, 158, 154, 0.89, 0, "helmet")])
        self.assertEqual(f1[0].track_id, f2[0].track_id)
        self.assertEqual(f2[0].track_id, f3[0].track_id)

    def test_unmatched_low_confidence_does_not_spawn_new_track(self) -> None:
        tracker = ByteStyleTracker(high_thresh=0.5, low_thresh=0.15)
        out = tracker.update([RawDetection(10, 10, 50, 50, 0.25, 0, "helmet")])
        self.assertEqual(len(out), 0)

    def test_class_separation(self) -> None:
        tracker = ByteStyleTracker(high_thresh=0.5, low_thresh=0.15)
        a = tracker.update([RawDetection(10, 10, 100, 100, 0.9, 0, "helmet")])
        b = tracker.update([RawDetection(10, 10, 100, 100, 0.9, 1, "no_helmet")])
        self.assertNotEqual(a[0].track_id, b[0].track_id)


if __name__ == "__main__":
    unittest.main()
