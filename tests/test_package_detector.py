"""Tests for package candidate suppression and default constraints."""

from __future__ import annotations

import unittest

import numpy as np

from core.detector import DetectionConfig
from core.package_detector import PackageCandidate, suppress_overlaps


def candidate(corners: list[list[int]], score: float) -> PackageCandidate:
    points = np.asarray(corners, dtype=np.int32)
    return PackageCandidate(
        contour=points.reshape(-1, 1, 2),
        corners=points,
        area=10000.0,
        perimeter=400.0,
        solidity=0.95,
        rectangularity=0.90,
        aspect_ratio=1.5,
        angles=[90.0] * 4,
        score=score,
        corner_source="convex_hull",
    )


class PackageDetectorTests(unittest.TestCase):
    def test_required_defaults(self) -> None:
        config = DetectionConfig()
        self.assertEqual(config.algorithm_mode, "fusion")
        self.assertEqual(config.min_area_ratio, 0.005)
        self.assertEqual(config.max_area_ratio, 0.70)
        self.assertEqual(config.min_solidity, 0.85)
        self.assertEqual(config.min_rectangularity, 0.65)
        self.assertEqual((config.min_aspect_ratio, config.max_aspect_ratio), (1.0, 5.0))
        self.assertEqual((config.min_corner_angle, config.max_corner_angle), (60.0, 120.0))
        self.assertEqual(config.package_iou_threshold, 0.40)
        self.assertEqual(config.max_targets, 5)
        self.assertEqual(config.min_line_length_ratio, 0.04)
        self.assertEqual(config.angle_cluster_tolerance, 12.0)
        self.assertEqual(config.min_edge_support, 0.20)
        self.assertEqual(config.acceptance_threshold, 0.52)
        self.assertEqual(config.polygon_iou_threshold, 0.45)
        self.assertFalse(config.show_contours)

    def test_nms_keeps_higher_score_above_iou_threshold(self) -> None:
        high = candidate([[10, 10], [210, 10], [210, 160], [10, 160]], 0.92)
        duplicate = candidate([[25, 20], [225, 20], [225, 170], [25, 170]], 0.70)
        separate = candidate([[300, 20], [480, 20], [480, 170], [300, 170]], 0.80)
        accepted = suppress_overlaps([duplicate, separate, high], 0.40, 3)
        self.assertEqual(accepted, [high, separate])

    def test_max_target_limit(self) -> None:
        items = [
            candidate([[x, 0], [x + 80, 0], [x + 80, 100], [x, 100]], 0.9 - x / 1000)
            for x in (0, 120, 240)
        ]
        self.assertEqual(len(suppress_overlaps(items, 0.40, 2)), 2)


if __name__ == "__main__":
    unittest.main()
