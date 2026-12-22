"""Unit tests for label normalization and multi-mode compliance association."""

from __future__ import annotations

import unittest

from backend.compliance.debouncer import ViolationDebouncer
from backend.compliance.engine import (
    ComplianceEngine,
    RawDetection,
    infer_model_mode,
    normalize_label,
)


class ComplianceTests(unittest.TestCase):
    def test_normalize_label_fixes_legacy_mismatch(self) -> None:
        self.assertEqual(normalize_label("motorcycle-helmets"), "helmet")
        self.assertEqual(normalize_label("Safety_Helmet"), "helmet")
        self.assertEqual(normalize_label("hardhat"), "helmet")
        self.assertEqual(normalize_label("no-helmet"), "no_helmet")
        self.assertEqual(normalize_label("without_helmet"), "no_helmet")
        self.assertEqual(normalize_label("No Helmet"), "no_helmet")
        self.assertEqual(normalize_label("face"), "no_helmet")
        self.assertEqual(normalize_label("bare_face"), "no_helmet")
        self.assertEqual(normalize_label("rider"), "person")
        self.assertEqual(normalize_label("person"), "person")

    def test_infer_model_mode(self) -> None:
        self.assertEqual(infer_model_mode({0: "motorcycle-helmets"}), "helmet_only")
        self.assertEqual(infer_model_mode({0: "helmet", 1: "no_helmet"}), "multi_class")
        self.assertEqual(infer_model_mode({0: "helmet", 1: "face"}), "multi_class")
        self.assertEqual(infer_model_mode({0: "motorcycle-helmets", 1: "person"}), "dual_stage")

    def test_helmet_only_mode_does_not_false_alarm_on_empty_frame(self) -> None:
        engine = ComplianceEngine()
        res = engine.evaluate([], 640, 480, model_mode="helmet_only")
        self.assertFalse(res.alert_active)
        self.assertEqual(res.frame_status, "no_person")
        self.assertEqual(res.confirmed_violations, 0)

    def test_dual_stage_matches_helmet_to_head_and_flags_missing(self) -> None:
        debouncer = ViolationDebouncer(confirm_frames=2, clear_frames=2, cooldown_seconds=10.0)
        engine = ComplianceEngine(debouncer=debouncer)

        person_with_helmet = RawDetection(100, 100, 220, 400, 0.92, 1, "person", track_id=1)
        helmet_on_head = RawDetection(125, 95, 195, 165, 0.88, 0, "motorcycle-helmets", track_id=10)
        person_bare = RawDetection(350, 100, 470, 400, 0.90, 1, "person", track_id=2)

        res1 = engine.evaluate(
            [person_with_helmet, helmet_on_head, person_bare],
            640,
            480,
            model_mode="dual_stage",
            now=1.0,
        )
        self.assertEqual(res1.compliant_count, 1)
        self.assertEqual(res1.pending_violations, 1)
        self.assertFalse(res1.alert_active)
        self.assertEqual(len(res1.events), 0)

        res2 = engine.evaluate(
            [person_with_helmet, helmet_on_head, person_bare],
            640,
            480,
            model_mode="dual_stage",
            now=1.1,
        )
        self.assertEqual(res2.confirmed_violations, 1)
        self.assertTrue(res2.alert_active)
        self.assertEqual(len(res2.events), 1)
        self.assertEqual(res2.events[0].track_id, 2)

    def test_zone_filtering_ignores_subject_outside_roi(self) -> None:
        debouncer = ViolationDebouncer(confirm_frames=1, clear_frames=1, cooldown_seconds=0.0)
        engine = ComplianceEngine(debouncer=debouncer)
        zones = [("gate_lane", [(0.0, 0.0), (0.4, 0.0), (0.4, 1.0), (0.0, 1.0)], True, "high")]
        outside_violation = RawDetection(700, 100, 780, 180, 0.95, 1, "no_helmet", track_id=5)
        res = engine.evaluate([outside_violation], 1000, 500, model_mode="multi_class", zones=zones)
        self.assertFalse(res.alert_active)
        self.assertEqual(len(res.events), 0)
        self.assertFalse(res.detections[0].in_zone)


if __name__ == "__main__":
    unittest.main()
