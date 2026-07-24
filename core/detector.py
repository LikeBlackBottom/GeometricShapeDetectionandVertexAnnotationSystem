"""End-to-end geometric shape detector and annotation renderer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from core.package_detector import extract_package_candidates, suppress_overlaps
from core.fusion_detector import run_fusion_pipeline
from core.preprocessing import preprocess, preprocess_package, resize_for_detection
from core.shape_classifier import classify_shape
from core.vertex_sorter import sort_vertices_clockwise
from utils.geometry import bounding_box_iou, contour_center


@dataclass
class DetectionConfig:
    """User-adjustable detection and drawing settings."""

    algorithm_mode: str = "fusion"
    mode: str = "auto"
    min_area_ratio: float = 0.005
    max_area_ratio: float = 0.70
    min_solidity: float = 0.85
    min_rectangularity: float = 0.65
    min_aspect_ratio: float = 1.0
    max_aspect_ratio: float = 5.0
    min_corner_angle: float = 60.0
    max_corner_angle: float = 120.0
    package_iou_threshold: float = 0.40
    max_targets: int = 5
    epsilon_ratio: float = 0.02
    circularity_threshold: float = 0.82
    max_processing_side: int = 1600
    gaussian_kernel: int = 5
    canny_sigma: float = 0.33
    morph_kernel: int = 5
    close_iterations: int = 2
    fusion_min_solidity: float = 0.50
    fusion_min_rectangularity: float = 0.30
    fusion_aspect_ratio_min: float = 0.60
    fusion_aspect_ratio_max: float = 8.0
    min_line_length_ratio: float = 0.04
    angle_cluster_tolerance: float = 12.0
    collinear_angle_tolerance: float = 10.0
    collinear_distance_tolerance: float = 15.0
    max_lines: int = 250
    fusion_min_corner_angle: float = 25.0
    fusion_max_corner_angle: float = 155.0
    min_edge_support: float = 0.20
    ransac_iterations: int = 300
    inlier_angle_threshold: float = 5.0
    acceptance_threshold: float = 0.52
    debug_candidate_count: int = 10
    polygon_iou_threshold: float = 0.45
    center_distance_ratio: float = 0.08
    show_support_lines: bool = False
    show_vanishing_points: bool = False
    show_candidate_quads: bool = False
    show_rejected_candidates: bool = False
    show_intermediate_images: bool = False
    show_contours: bool = False
    show_centers: bool = True
    show_vertex_labels: bool = True
    show_shape_names: bool = True


VERTEX_COLORS = [
    (50, 70, 240),
    (70, 200, 80),
    (240, 120, 40),
    (20, 210, 240),
    (210, 70, 200),
    (220, 210, 40),
    (30, 145, 255),
    (180, 100, 255),
]


class ShapeDetector:
    """Detect and annotate multiple closed two-dimensional shapes."""

    def __init__(self, config: DetectionConfig | None = None) -> None:
        self.config = config or DetectionConfig()

    def detect(self, original: np.ndarray) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Detect shapes and return an original-resolution annotated image."""
        result, shapes, _ = self.detect_with_debug(original)
        return result, shapes

    def detect_with_debug(
        self, original: np.ndarray
    ) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
        """Detect shapes and include intermediate images and candidate diagnostics."""
        if original is None or original.size == 0:
            raise ValueError("输入图片为空。")
        if self.config.algorithm_mode in {"fusion", "debug"}:
            return self._detect_fusion(original)
        if self.config.algorithm_mode == "package":
            result, shapes = self._detect_packages(original)
            return result, shapes, {}
        if self.config.algorithm_mode != "general":
            raise ValueError(f"未知识别算法：{self.config.algorithm_mode}")
        result, shapes = self._detect_general(original)
        return result, shapes, {}

    def _detect_fusion(
        self, original: np.ndarray
    ) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
        """Run contour/line/vanishing-point fusion and map results to the original."""
        accepted, debug, scale = run_fusion_pipeline(original, self.config)
        inverse_scale = 1.0 / scale
        shapes: list[dict[str, Any]] = []
        for candidate in accepted:
            corners = np.rint(
                candidate["quad"].astype(np.float64) * inverse_scale
            ).astype(np.int32)
            mapped_contour = np.rint(
                candidate["contour"].astype(np.float64) * inverse_scale
            ).astype(np.int32)
            center_x, center_y = np.rint(corners.mean(axis=0)).astype(int)
            x, y, width, height = cv2.boundingRect(corners.reshape(-1, 1, 2))
            features = candidate["features"]
            shapes.append(
                {
                    "id": 0,
                    "shape_type": "fusion_package",
                    "shape_name": "包装盒",
                    "display_name": "Package",
                    "contour": mapped_contour,
                    "vertices": [
                        {"label": f"P{index}", "x": int(point[0]), "y": int(point[1])}
                        for index, point in enumerate(corners, start=1)
                    ],
                    "vertex_count": 4,
                    "center": {"x": int(center_x), "y": int(center_y)},
                    "area": candidate["area"] * inverse_scale * inverse_scale,
                    "perimeter": candidate["perimeter"] * inverse_scale,
                    "circularity": 0.0,
                    "bounding_box": {
                        "x": x,
                        "y": y,
                        "width": width,
                        "height": height,
                    },
                    "radius": 0.0,
                    "solidity": candidate["solidity"],
                    "rectangularity": candidate["rectangularity"],
                    "aspect_ratio": candidate["aspect_ratio"],
                    "corner_angles": features["angles"],
                    "score": candidate["final_score"],
                    "corner_source": candidate["corner_source"],
                    "edge_support": features["edge_support"]["mean_support"],
                    "line_structure": features["line_structure"],
                    "vanishing_score": features["vanishing_score"],
                    "sources": candidate["sources"],
                }
            )
        shapes.sort(key=lambda item: (item["center"]["y"], item["center"]["x"]))
        for identifier, shape in enumerate(shapes, start=1):
            shape["id"] = identifier
        annotated = original.copy()
        if self.config.show_support_lines:
            for line in debug.get("filtered_lines", []):
                p1 = tuple(
                    np.rint(np.asarray(line["p1"]) * inverse_scale).astype(int)
                )
                p2 = tuple(
                    np.rint(np.asarray(line["p2"]) * inverse_scale).astype(int)
                )
                cv2.line(annotated, p1, p2, (90, 150, 210), 1, cv2.LINE_AA)
        if self.config.show_candidate_quads:
            for candidate in debug.get("_all_candidates", []):
                if (
                    not candidate.get("accepted", False)
                    and not self.config.show_rejected_candidates
                ):
                    continue
                quad = np.rint(
                    candidate["quad"].astype(np.float64) * inverse_scale
                ).astype(np.int32)
                color = (
                    (60, 210, 80)
                    if candidate.get("accepted", False)
                    else (80, 140, 230)
                )
                cv2.polylines(
                    annotated,
                    [quad.reshape(-1, 1, 2)],
                    True,
                    color,
                    1,
                    cv2.LINE_AA,
                )
        if self.config.show_vanishing_points:
            for vp in debug.get("vanishing_points", []):
                point = vp.get("point")
                if point is None:
                    continue
                mapped = np.rint(np.asarray(point) * inverse_scale).astype(int)
                if (
                    0 <= mapped[0] < annotated.shape[1]
                    and 0 <= mapped[1] < annotated.shape[0]
                ):
                    cv2.drawMarker(
                        annotated,
                        tuple(mapped),
                        (230, 80, 210),
                        cv2.MARKER_CROSS,
                        24,
                        3,
                    )
        annotated = self._draw_annotations(annotated, shapes)
        if debug["images"]:
            debug["images"]["最终结果"] = annotated
        return annotated, shapes, debug

    def _detect_packages(
        self, original: np.ndarray
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Detect only large rectangular outer-packaging targets."""
        processing, scale = resize_for_detection(original, self.config.max_processing_side)
        mask = preprocess_package(processing)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = extract_package_candidates(
            contours,
            processing.shape[:2],
            min_area_ratio=self.config.min_area_ratio,
            max_area_ratio=self.config.max_area_ratio,
            min_solidity=self.config.min_solidity,
            min_rectangularity=self.config.min_rectangularity,
            min_aspect_ratio=self.config.min_aspect_ratio,
            max_aspect_ratio=self.config.max_aspect_ratio,
            min_angle=self.config.min_corner_angle,
            max_angle=self.config.max_corner_angle,
            epsilon_ratio=self.config.epsilon_ratio,
        )
        accepted = suppress_overlaps(
            candidates, self.config.package_iou_threshold, self.config.max_targets
        )

        inverse_scale = 1.0 / scale
        shapes: list[dict[str, Any]] = []
        for candidate in accepted:
            mapped_contour = np.rint(
                candidate.contour.astype(np.float64) * inverse_scale
            ).astype(np.int32)
            corners = np.rint(
                candidate.corners.astype(np.float64) * inverse_scale
            ).astype(np.int32)
            center_x, center_y = np.rint(corners.mean(axis=0)).astype(int)
            x, y, width, height = cv2.boundingRect(corners.reshape(-1, 1, 2))
            shapes.append(
                {
                    "id": 0,
                    "shape_type": "package",
                    "shape_name": "包装盒",
                    "display_name": "Package",
                    "contour": mapped_contour,
                    "vertices": [
                        {"label": f"P{index}", "x": int(point[0]), "y": int(point[1])}
                        for index, point in enumerate(corners, start=1)
                    ],
                    "vertex_count": 4,
                    "center": {"x": int(center_x), "y": int(center_y)},
                    "area": candidate.area * inverse_scale * inverse_scale,
                    "perimeter": candidate.perimeter * inverse_scale,
                    "circularity": 0.0,
                    "bounding_box": {
                        "x": x,
                        "y": y,
                        "width": width,
                        "height": height,
                    },
                    "radius": 0.0,
                    "solidity": candidate.solidity,
                    "rectangularity": candidate.rectangularity,
                    "aspect_ratio": candidate.aspect_ratio,
                    "corner_angles": candidate.angles,
                    "score": candidate.score,
                    "corner_source": candidate.corner_source,
                }
            )
        shapes.sort(key=lambda item: (item["center"]["y"], item["center"]["x"]))
        for identifier, shape in enumerate(shapes, start=1):
            shape["id"] = identifier
        return self._draw_annotations(original.copy(), shapes), shapes

    def _detect_general(
        self, original: np.ndarray
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Run the retained general geometric-shape algorithm."""
        processing, scale = resize_for_detection(original, self.config.max_processing_side)
        mask = preprocess(processing, self.config.mode)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = self._filter_candidates(contours, processing.shape[:2])
        candidates.sort(key=cv2.contourArea, reverse=True)

        accepted: list[tuple[np.ndarray, tuple[int, int, int, int]]] = []
        for contour in candidates:
            box = cv2.boundingRect(contour)
            if any(bounding_box_iou(box, other_box) > 0.82 for _, other_box in accepted):
                continue
            accepted.append((contour, box))

        shapes: list[dict[str, Any]] = []
        inverse_scale = 1.0 / scale
        for contour, _ in accepted:
            mapped_contour = np.rint(contour.astype(np.float64) * inverse_scale).astype(np.int32)
            perimeter = float(cv2.arcLength(mapped_contour, True))
            area = float(cv2.contourArea(mapped_contour))
            approximation = cv2.approxPolyDP(
                mapped_contour, self.config.epsilon_ratio * perimeter, True
            )
            vertices = sort_vertices_clockwise(approximation.reshape(-1, 2))
            classification = classify_shape(
                vertices, area, perimeter, self.config.circularity_threshold
            )
            center_x, center_y = contour_center(mapped_contour)
            x, y, width, height = cv2.boundingRect(mapped_contour)
            is_circle = classification.shape_type == "circle"
            display_vertices = np.empty((0, 2), dtype=np.int32) if is_circle else vertices
            radius = 0.0
            if is_circle:
                (_, _), radius = cv2.minEnclosingCircle(mapped_contour)
            shape: dict[str, Any] = {
                "id": 0,
                "shape_type": classification.shape_type,
                "shape_name": classification.shape_name,
                "display_name": classification.display_name,
                "contour": mapped_contour,
                "vertices": [
                    {"label": f"P{index}", "x": int(point[0]), "y": int(point[1])}
                    for index, point in enumerate(display_vertices, start=1)
                ],
                "vertex_count": int(len(display_vertices)),
                "center": {"x": center_x, "y": center_y},
                "area": area,
                "perimeter": perimeter,
                "circularity": classification.circularity,
                "bounding_box": {"x": x, "y": y, "width": width, "height": height},
                "radius": float(radius),
                "solidity": 0.0,
                "rectangularity": 0.0,
                "aspect_ratio": 0.0,
                "score": 0.0,
                "corner_source": "",
            }
            shapes.append(shape)

        shapes.sort(key=lambda item: (item["center"]["y"], item["center"]["x"]))
        for identifier, shape in enumerate(shapes, start=1):
            shape["id"] = identifier
        annotated = self._draw_annotations(original.copy(), shapes)
        return annotated, shapes

    def _filter_candidates(
        self, contours: list[np.ndarray], shape: tuple[int, int]
    ) -> list[np.ndarray]:
        height, width = shape
        image_area = float(height * width)
        minimum = image_area * self.config.min_area_ratio
        output: list[np.ndarray] = []
        for contour in contours:
            area = float(cv2.contourArea(contour))
            perimeter = float(cv2.arcLength(contour, True))
            if area < minimum or perimeter < 20 or area > image_area * 0.92:
                continue
            x, y, box_width, box_height = cv2.boundingRect(contour)
            if min(box_width, box_height) < 5:
                continue
            if max(box_width, box_height) / max(1, min(box_width, box_height)) > 15:
                continue
            touches_all_edges = (
                x <= 2
                and y <= 2
                and x + box_width >= width - 2
                and y + box_height >= height - 2
            )
            if touches_all_edges:
                continue
            output.append(contour)
        return output

    def _draw_annotations(
        self, image: np.ndarray, shapes: list[dict[str, Any]]
    ) -> np.ndarray:
        height, width = image.shape[:2]
        base = max(height, width)
        thickness = max(2, round(base / 700))
        radius = max(5, round(base / 250))
        font_scale = max(0.5, min(1.1, base / 1300))

        for shape in shapes:
            contour = shape["contour"]
            center = (shape["center"]["x"], shape["center"]["y"])
            if shape["shape_type"] in {"package", "fusion_package"}:
                corners = np.array(
                    [[vertex["x"], vertex["y"]] for vertex in shape["vertices"]],
                    dtype=np.int32,
                ).reshape(-1, 1, 2)
                if self.config.show_contours:
                    cv2.drawContours(image, [contour], -1, (120, 130, 145), 1)
                cv2.polylines(
                    image, [corners], True, (80, 230, 255), thickness + 1, cv2.LINE_AA
                )
            elif self.config.show_contours:
                if shape["shape_type"] == "circle":
                    cv2.circle(
                        image, center, int(round(shape["radius"])), (80, 230, 255), thickness
                    )
                else:
                    cv2.drawContours(image, [contour], -1, (80, 230, 255), thickness)
            if self.config.show_centers:
                cv2.drawMarker(
                    image,
                    center,
                    (255, 255, 255),
                    cv2.MARKER_CROSS,
                    max(12, radius * 2),
                    thickness,
                )
                cv2.drawMarker(
                    image,
                    center,
                    (20, 40, 50),
                    cv2.MARKER_CROSS,
                    max(8, radius),
                    max(1, thickness - 1),
                )
            for index, vertex in enumerate(shape["vertices"]):
                point = (vertex["x"], vertex["y"])
                color = VERTEX_COLORS[index % len(VERTEX_COLORS)]
                cv2.circle(image, point, radius + 2, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(image, point, radius, color, -1, cv2.LINE_AA)
                if self.config.show_vertex_labels:
                    # Put labels for upper vertices inside the shape so they do
                    # not collide with the shape name drawn above the contour.
                    label_y = (
                        point[1] + radius * 3
                        if point[1] < center[1]
                        else point[1] - radius - 3
                    )
                    self._outlined_text(
                        image,
                        vertex["label"],
                        (point[0] + radius + 4, label_y),
                        font_scale,
                        color,
                        thickness,
                    )
            if self.config.show_shape_names:
                box = shape["bounding_box"]
                label = f"{shape['display_name']} #{shape['id']}"
                if shape["shape_type"] == "circle":
                    label += f"  R={shape['radius']:.0f}"
                elif shape["shape_type"] in {"package", "fusion_package"}:
                    label += f"  {shape['score']:.2f}"
                self._outlined_text(
                    image,
                    label,
                    (box["x"], max(24, box["y"] - 10)),
                    font_scale,
                    (80, 230, 255),
                    thickness,
                )
        return image

    @staticmethod
    def _outlined_text(
        image: np.ndarray,
        text: str,
        origin: tuple[int, int],
        scale: float,
        color: tuple[int, int, int],
        thickness: int,
    ) -> None:
        cv2.putText(
            image,
            text,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (20, 20, 20),
            thickness + 3,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            text,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            max(1, thickness),
            cv2.LINE_AA,
        )
