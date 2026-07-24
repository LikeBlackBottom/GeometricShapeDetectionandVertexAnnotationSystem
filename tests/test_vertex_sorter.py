"""Tests for deterministic clockwise vertex ordering."""

from __future__ import annotations

import itertools
import unittest

import numpy as np

from core.vertex_sorter import sort_box_corners, sort_vertices_clockwise


class VertexSorterTests(unittest.TestCase):
    def test_triangle_is_stable_for_all_input_orders(self) -> None:
        points = [(40, 10), (90, 80), (10, 80)]
        expected = sort_vertices_clockwise(points)
        for permutation in itertools.permutations(points):
            np.testing.assert_array_equal(sort_vertices_clockwise(permutation), expected)

    def test_rectangle_starts_at_top_left_and_is_clockwise(self) -> None:
        points = [(90, 80), (10, 10), (10, 80), (90, 10)]
        actual = sort_vertices_clockwise(points)
        np.testing.assert_array_equal(
            actual, np.array([[10, 10], [90, 10], [90, 80], [10, 80]], dtype=np.int32)
        )

    def test_rotated_polygon_has_fixed_p1(self) -> None:
        points = [(50, 5), (95, 45), (70, 95), (20, 85), (5, 35)]
        actual = sort_vertices_clockwise(reversed(points))
        self.assertEqual(tuple(actual[0]), (50, 5))

    def test_box_corners_start_at_top_left(self) -> None:
        points = [(420, 120), (90, 155), (120, 520), (450, 490)]
        actual = sort_box_corners([points[2], points[0], points[3], points[1]])
        np.testing.assert_array_equal(
            actual,
            np.array(
                [[90, 155], [420, 120], [450, 490], [120, 520]], dtype=np.int32
            ),
        )


if __name__ == "__main__":
    unittest.main()
