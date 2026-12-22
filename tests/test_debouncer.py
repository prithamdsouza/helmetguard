"""Unit tests for temporal violation debouncing and cooldown hysteresis."""

from __future__ import annotations

import unittest

from backend.compliance.debouncer import ViolationDebouncer


class DebouncerTests(unittest.TestCase):
    def test_requires_consecutive_frames_to_confirm(self) -> None:
        deb = ViolationDebouncer(confirm_frames=3, clear_frames=2, cooldown_seconds=10.0)
        d1 = deb.update(1, True, now=1.0)
        d2 = deb.update(1, True, now=1.2)
        d3 = deb.update(1, True, now=1.4)
        self.assertEqual(d1.status, "pending_violation")
        self.assertFalse(d1.should_emit_incident)
        self.assertEqual(d2.status, "pending_violation")
        self.assertEqual(d3.status, "violation")
        self.assertTrue(d3.should_emit_incident)

    def test_cooldown_prevents_incident_flood(self) -> None:
        deb = ViolationDebouncer(confirm_frames=2, clear_frames=2, cooldown_seconds=5.0)
        deb.update(7, True, now=10.0)
        confirmed = deb.update(7, True, now=10.1)
        repeated = deb.update(7, True, now=12.0)
        after_cooldown = deb.update(7, True, now=16.0)
        self.assertTrue(confirmed.should_emit_incident)
        self.assertFalse(repeated.should_emit_incident)
        self.assertTrue(after_cooldown.should_emit_incident)

    def test_hysteresis_clears_only_after_clear_frames(self) -> None:
        deb = ViolationDebouncer(confirm_frames=2, clear_frames=2, cooldown_seconds=10.0)
        deb.update(3, True, now=1.0)
        deb.update(3, True, now=1.1)
        still_viol = deb.update(3, False, now=1.2)
        cleared = deb.update(3, False, now=1.3)
        self.assertEqual(still_viol.status, "violation")
        self.assertEqual(cleared.status, "compliant")

    def test_prune_stale_removes_inactive_tracks(self) -> None:
        deb = ViolationDebouncer(stale_seconds=5.0)
        deb.update(1, False, now=1.0)
        deb.update(2, False, now=9.0)
        removed = deb.prune_stale(active_track_ids=[2], now=10.0)
        self.assertEqual(removed, 1)
        count, _ = deb.stats()
        self.assertEqual(count, 1)


if __name__ == "__main__":
    unittest.main()
