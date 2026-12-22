"""Integration tests for FastAPI endpoints using a deterministic stub engine."""

from __future__ import annotations

import importlib.util
import io
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List

from PIL import Image

HAS_FASTAPI = (
    importlib.util.find_spec("fastapi") is not None
    and importlib.util.find_spec("httpx") is not None
)


@unittest.skipUnless(HAS_FASTAPI, "fastapi and httpx required for API integration tests")
class ApiIntegrationTests(unittest.TestCase):
    def _make_app(self, tmp_dir: str):
        from backend.compliance.engine import RawDetection
        from backend.config import Settings
        from backend.inference.base import DetectorEngine
        from backend.main import create_app

        class StubEngine(DetectorEngine):
            backend_name = "stub"
            model_path = "stub.pt"
            loaded = True

            @property
            def class_names(self) -> Dict[int, str]:
                return {0: "helmet", 1: "no_helmet"}

            def predict(
                self, image: Image.Image, conf_threshold: float, iou_threshold: float
            ) -> List[RawDetection]:
                return [RawDetection(100, 100, 200, 200, 0.91, 1, "no_helmet")]

        settings = Settings(
            db_path=Path(tmp_dir) / "api_test.db",
            violation_confirm_frames=2,
            violation_clear_frames=1,
            incident_cooldown_seconds=5.0,
        )
        return create_app(settings=settings, engine_override=StubEngine())

    def _jpeg_bytes(self) -> bytes:
        buf = io.BytesIO()
        Image.new("RGB", (320, 240), (60, 60, 60)).save(buf, format="JPEG")
        return buf.getvalue()

    def test_full_detection_incident_and_metrics_flow(self) -> None:
        from fastapi.testclient import TestClient

        with tempfile.TemporaryDirectory() as tmp:
            app = self._make_app(tmp)
            with TestClient(app) as client:
                health = client.get("/health")
                self.assertEqual(health.status_code, 200)
                self.assertTrue(health.json()["ready"])
                self.assertEqual(health.json()["model_mode"], "multi_class")

                frame = self._jpeg_bytes()
                r1 = client.post(
                    "/api/v1/detect",
                    files={"frame": ("f1.jpg", frame, "image/jpeg")},
                    data={"confidence_threshold": "0.55"},
                )
                self.assertEqual(r1.status_code, 200)
                self.assertEqual(r1.json()["summary"]["pending_violations"], 1)
                self.assertEqual(len(r1.json()["new_incidents"]), 0)

                r2 = client.post(
                    "/api/v1/detect",
                    files={"frame": ("f2.jpg", frame, "image/jpeg")},
                    data={"confidence_threshold": "55"},
                )
                self.assertEqual(r2.status_code, 200)
                self.assertEqual(r2.json()["summary"]["confirmed_violations"], 1)
                self.assertEqual(len(r2.json()["new_incidents"]), 1)

                inc_list = client.get("/api/v1/incidents")
                self.assertEqual(inc_list.status_code, 200)
                self.assertEqual(len(inc_list.json()), 1)

                inc_id = inc_list.json()[0]["id"]
                ack = client.patch(
                    f"/api/v1/incidents/{inc_id}",
                    json={"acknowledged": True, "notes": "Reviewed"},
                )
                self.assertEqual(ack.status_code, 200)
                self.assertTrue(ack.json()["acknowledged"])

                metrics = client.get("/metrics")
                self.assertEqual(metrics.status_code, 200)
                self.assertIn("helmetguard_frames_total", metrics.text)

                telemetry = client.get("/api/v1/telemetry")
                self.assertEqual(telemetry.status_code, 200)
                self.assertEqual(telemetry.json()["total_frames"], 2)


if __name__ == "__main__":
    unittest.main()
