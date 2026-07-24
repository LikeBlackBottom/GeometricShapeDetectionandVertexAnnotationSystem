"""Integration tests for the complete detection pipeline."""

from __future__ import annotations

import unittest

from core.detector import DetectionConfig, ShapeDetector
from core.image_io import read_image
from tests.generate_test_images import generate_all


class DetectorIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.paths = generate_all()

    def test_standard_scene_detects_six_expected_shapes(self) -> None:
        config = DetectionConfig(
            algorithm_mode="general", min_area_ratio=0.001, show_contours=True
        )
        _, shapes = ShapeDetector(config).detect(read_image(self.paths[0]))
        self.assertEqual(
            {shape["shape_type"] for shape in shapes},
            {"triangle", "rectangle", "square", "pentagon", "hexagon", "circle"},
        )
        circle = next(shape for shape in shapes if shape["shape_type"] == "circle")
        self.assertEqual(circle["vertex_count"], 0)
        self.assertEqual(circle["vertices"], [])
        self.assertGreater(circle["radius"], 0)

    def test_blank_scene_has_no_false_detection(self) -> None:
        _, shapes = ShapeDetector().detect(read_image(self.paths[6]))
        self.assertEqual(shapes, [])

    def test_package_mode_ignores_wood_text_and_internal_art(self) -> None:
        config = DetectionConfig(
            algorithm_mode="package",
            min_area_ratio=0.015,
            max_area_ratio=0.65,
            max_targets=3,
        )
        _, shapes = ShapeDetector(config).detect(read_image(self.paths[7]))
        self.assertEqual(len(shapes), 2)
        self.assertTrue(all(shape["shape_type"] == "package" for shape in shapes))
        self.assertTrue(all(shape["vertex_count"] == 4 for shape in shapes))
        self.assertTrue(all(len(shape["vertices"]) == 4 for shape in shapes))
        centers = sorted(shape["center"]["x"] for shape in shapes)
        self.assertLess(centers[0], 600)
        self.assertGreater(centers[1], 600)

    def test_fusion_mode_keeps_both_main_synthetic_packages(self) -> None:
        _, shapes, debug = ShapeDetector().detect_with_debug(
            read_image(self.paths[7])
        )
        image_area = 760 * 1200
        main_shapes = [shape for shape in shapes if shape["area"] / image_area > 0.10]
        self.assertGreaterEqual(len(main_shapes), 2)
        self.assertTrue(all(shape["vertex_count"] == 4 for shape in shapes))
        self.assertGreater(debug["stats"]["filtered_line_count"], 0)


if __name__ == "__main__":
    unittest.main()
