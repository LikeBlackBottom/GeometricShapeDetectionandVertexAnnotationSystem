"""Unit tests for line, clustering, vanishing and edge-support components."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from core.line_cluster import cluster_line_directions
from core.line_detector import filter_line_segments
from core.quad_builder import calculate_edge_support
from core.vanishing_point import estimate_vanishing_point


def line(
    p1: tuple[float, float], p2: tuple[float, float], angle: float
) -> dict[str, object]:
    length = float(np.linalg.norm(np.asarray(p2) - np.asarray(p1)))
    return {
        "p1": p1,
        "p2": p2,
        "center": ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2),
        "length": length,
        "angle": angle,
        "source": "test",
        "weight": 1.0,
    }


class FusionComponentTests(unittest.TestCase):
    def test_short_text_lines_are_filtered_by_relative_length(self) -> None:
        lines = [
            line((0, 0), (15, 0), 0.0),
            line((0, 40), (180, 40), 0.0),
        ]
        retained = filter_line_segments(lines, (400, 600), min_length_ratio=0.04)
        self.assertEqual(len(retained), 1)
        self.assertEqual(retained[0]["length"], 180.0)

    def test_direction_clustering_handles_180_degree_angles(self) -> None:
        lines = [
            line((0, 0), (100, 2), 1.0),
            line((0, 20), (-100, 18), 179.0),
            line((20, 0), (22, 100), 89.0),
            line((50, 0), (48, 100), 91.0),
        ]
        clusters = cluster_line_directions(lines, tolerance=8.0)
        self.assertEqual(len(clusters), 2)
        self.assertEqual(sorted(cluster["line_count"] for cluster in clusters), [2, 2])

    def test_parallel_group_returns_infinite_like_vanishing_point(self) -> None:
        lines = [
            line((0, 10), (200, 10), 0.0),
            line((0, 60), (200, 60), 0.0),
            line((0, 110), (200, 110), 0.0),
        ]
        cluster = {
            "group_id": 0,
            "mean_angle": 0.0,
            "lines": lines,
            "line_count": 3,
        }
        result = estimate_vanishing_point(cluster, (200, 300))
        self.assertTrue(result["is_infinite_like"])
        self.assertEqual(result["support_count"], 3)

    def test_edge_support_accepts_four_clean_sides(self) -> None:
        edge_map = np.zeros((240, 320), dtype=np.uint8)
        quad = np.array([[50, 40], [270, 40], [270, 200], [50, 200]], np.int32)
        cv2.polylines(edge_map, [quad.reshape(-1, 1, 2)], True, 255, 2)
        support = calculate_edge_support(quad, edge_map)
        self.assertEqual(support["supported_edge_count"], 4)
        self.assertGreater(support["mean_support"], 0.95)


if __name__ == "__main__":
    unittest.main()
