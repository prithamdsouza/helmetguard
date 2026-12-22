"""Unit tests for SQLite incident store and dataset/evaluation utilities."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from backend.schemas import ZoneCreate, ZonePoint
from backend.storage.incidents import IncidentStore
from ml.analyze_baseline import build_baseline_report
from ml.evaluate import compute_expected_calibration_error, sweep_confidence_thresholds
from ml.prepare_data import validate_yolo_label_line


class StorageAndMlTests(unittest.TestCase):
    def test_incident_crud_and_csv_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = IncidentStore(Path(tmp) / "test.db")
            rec = store.record_incident(
                track_id=4,
                zone_name="north_gate",
                severity="high",
                confidence=0.87,
                bbox=(10.0, 20.0, 110.0, 220.0),
                consecutive_frames=5,
            )
            self.assertEqual(store.count_incidents(), 1)
            ack = store.acknowledge_incident(rec.id, acknowledged=True, notes="Verified by guard")
            self.assertIsNotNone(ack)
            self.assertTrue(ack.acknowledged)
            self.assertEqual(ack.notes, "Verified by guard")

            csv_text = store.export_incidents_csv()
            self.assertIn("north_gate", csv_text)
            self.assertIn("Verified by guard", csv_text)

    def test_zone_upsert_and_delete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = IncidentStore(Path(tmp) / "zones.db")
            zone = store.upsert_zone(
                ZoneCreate(
                    name="entry_a",
                    points=[ZonePoint(x=0.1, y=0.1), ZonePoint(x=0.9, y=0.1), ZonePoint(x=0.5, y=0.9)],
                    severity="medium",
                )
            )
            self.assertEqual(len(store.list_zones()), 1)
            self.assertTrue(store.delete_zone(zone.id))
            self.assertEqual(len(store.list_zones()), 0)

    def test_yolo_label_validation(self) -> None:
        cls_id, err = validate_yolo_label_line("0 0.5 0.5 0.2 0.3", num_classes=3)
        self.assertEqual(cls_id, 0)
        self.assertIsNone(err)
        self.assertIsNotNone(validate_yolo_label_line("5 0.5 0.5 0.2 0.3", num_classes=3)[1])
        self.assertIsNotNone(validate_yolo_label_line("0 1.2 0.5 0.2 0.3", num_classes=3)[1])
        self.assertIsNotNone(validate_yolo_label_line("0 0.5 0.5 0.0 0.3", num_classes=3)[1])

    def test_ece_and_threshold_sweep(self) -> None:
        ece_info = compute_expected_calibration_error([0.9, 0.9, 0.1, 0.1], [1, 1, 0, 0], num_bins=5)
        self.assertLess(float(ece_info["ece"]), 0.15)
        sweep = sweep_confidence_thresholds(
            [(0.9, 1), (0.8, 1), (0.4, 0), (0.2, 0)],
            total_ground_truth=2,
            steps=9,
        )
        best = sweep["best_f1_operating_point"]
        self.assertAlmostEqual(float(best["f1"]), 1.0)

    def test_real_baseline_report_integrity(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        run_dir = repo_root / "runs" / "detect" / "train"
        if not (run_dir / "results.csv").exists():
            self.skipTest("Baseline results.csv not present")
        report = build_baseline_report(run_dir)
        self.assertEqual(report["model_artifact"]["epochs_completed"], 50)
        self.assertEqual(report["confusion_matrix_audit"]["true_positives"], 40)
        self.assertEqual(report["confusion_matrix_audit"]["false_positives_background"], 9)
        self.assertEqual(report["confusion_matrix_audit"]["false_negatives"], 1)
        generated = repo_root / "data" / "baseline_report.json"
        if generated.exists():
            loaded = json.loads(generated.read_text(encoding="utf-8"))
            self.assertEqual(len(loaded["epoch_history"]), 50)


if __name__ == "__main__":
    unittest.main()
