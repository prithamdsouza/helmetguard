"""Unit tests for spatial geometry and ROI polygon functions."""

from __future__ import annotations

import unittest

from backend.compliance.geometry import (
    box_in_zone,
    compute_iou,
    containment_ratio,
    head_region_box,
    matching_zones,
    point_in_polygon,
)


class GeometryTests(unittest.TestCase):
    def test_iou_identical_and_disjoint(self) -> None:
        self.assertAlmostEqual(compute_iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertAlmostEqual(compute_iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)

    def test_iou_partial_overlap(self) -> None:
        iou = compute_iou((0, 0, 10, 10), (5, 0, 15, 10))
        self.assertAlmostEqual(iou, 50.0 / 150.0, places=5)

    def test_containment_ratio(self) -> None:
        inner = (2, 2, 4, 4)
        outer = (0, 0, 10, 10)
        self.assertAlmostEqual(containment_ratio(inner, outer), 1.0)
        self.assertAlmostEqual(containment_ratio((8, 0, 12, 10), outer), 0.5)

    def test_head_region_box_crops_upper_fraction(self) -> None:
        head = head_region_box((100, 100, 200, 400), height_fraction=0.35, horizontal_pad=0.1)
        self.assertLess(head[0], 100)
        self.assertGreater(head[2], 200)
        self.assertAlmostEqual(head[3], 205.0)

    def test_point_in_polygon_concave(self) -> None:
        l_shape = [(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)]
        self.assertTrue(point_in_polygon((2, 8), l_shape))
        self.assertTrue(point_in_polygon((8, 2), l_shape))
        self.assertFalse(point_in_polygon((8, 8), l_shape))

    def test_matching_zones_defaults_to_full_frame(self) -> None:
        in_zone, names = matching_zones((10, 10, 50, 50), [], 100, 100)
        self.assertTrue(in_zone)
        self.assertEqual(names, ["full_frame"])

    def test_box_in_zone_normalized_coordinates(self) -> None:
        left_half = [(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)]
        self.assertTrue(box_in_zone((10, 10, 40, 40), left_half, 100, 100))
        self.assertFalse(box_in_zone((60, 10, 90, 40), left_half, 100, 100))


if __name__ == "__main__":
    unittest.main()
