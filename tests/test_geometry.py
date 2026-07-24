"""Tests for rule-based shape classification."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from core.shape_classifier import classify_shape
from core.vertex_sorter import sort_vertices_clockwise


def classify(points: list[tuple[int, int]]) -> str:
    contour = np.asarray(points, dtype=np.int32).reshape(-1, 1, 2)
    vertices = sort_vertices_clockwise(points)
    return classify_shape(
        vertices, cv2.contourArea(contour), cv2.arcLength(contour, True)
    ).shape_type


class ShapeClassifierTests(unittest.TestCase):
    def test_triangle(self) -> None:
        self.assertEqual(classify([(50, 0), (100, 90), (0, 90)]), "triangle")

    def test_rectangle(self) -> None:
        self.assertEqual(classify([(0, 0), (180, 0), (180, 90), (0, 90)]), "rectangle")

    def test_square(self) -> None:
        self.assertEqual(classify([(0, 0), (100, 0), (100, 100), (0, 100)]), "square")

    def test_pentagon(self) -> None:
        self.assertEqual(classify([(50, 0), (98, 35), (80, 92), (20, 92), (2, 35)]), "pentagon")

    def test_hexagon(self) -> None:
        self.assertEqual(
            classify([(25, 0), (75, 0), (100, 43), (75, 86), (25, 86), (0, 43)]),
            "hexagon",
        )

    def test_circle(self) -> None:
        angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        points = [(round(100 + 80 * np.cos(a)), round(100 + 80 * np.sin(a))) for a in angles]
        self.assertEqual(classify(points), "circle")

    def test_irregular_quadrilateral(self) -> None:
        self.assertEqual(classify([(0, 0), (150, 15), (95, 70), (5, 120)]), "irregular")


if __name__ == "__main__":
    unittest.main()
