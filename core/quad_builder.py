"""Contour and line based quadrilateral candidate construction."""

from __future__ import annotations

from itertools import combinations
import math
from typing import Any

import cv2
import numpy as np

from core.line_detector import Line, angle_difference
from core.vertex_sorter import sort_box_corners
from core.vanishing_point import line_intersection
from utils.geometry import polygon_angles


Candidate = dict[str, Any]


def calculate_edge_support(
    quad: np.ndarray, edge_map: np.ndarray, support_width: int | None = None
) -> dict[str, Any]:
    """Measure Canny support along each side while allowing small gaps."""
    height, width = edge_map.shape[:2]
    radius = support_width or max(2, round(min(height, width) * 0.006))
    inverse = np.where(edge_map > 0, 0, 255).astype(np.uint8)
    distance = cv2.distanceTransform(inverse, cv2.DIST_L2, 3)
    return _edge_support_from_distance(quad, distance, radius)


def _edge_support_from_distance(
    quad: np.ndarray, distance: np.ndarray, radius: int
) -> dict[str, Any]:
    corners = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    height, width = distance.shape[:2]
    supports: list[float] = []
    for index in range(4):
        start = corners[index]
        end = corners[(index + 1) % 4]
        length = max(2, int(round(np.linalg.norm(end - start))))
        samples = np.linspace(start, end, length)
        xs = np.clip(np.rint(samples[:, 0]).astype(int), 0, width - 1)
        ys = np.clip(np.rint(samples[:, 1]).astype(int), 0, height - 1)
        supports.append(float(np.mean(distance[ys, xs] <= radius)))
    return {
        "mean_support": float(np.mean(supports)),
        "min_support": float(min(supports)),
        "supported_edge_count": int(sum(value >= 0.20 for value in supports)),
        "edge_supports": supports,
    }


def foreground_contrast(quad: np.ndarray, gray: np.ndarray) -> float:
    """Compare the quadrilateral interior with a surrounding ring."""
    polygon = np.rint(quad).astype(np.int32).reshape(-1, 1, 2)
    mask = np.zeros(gray.shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, polygon, 255)
    radius = max(5, round(min(gray.shape) * 0.018))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1,) * 2)
    expanded = cv2.dilate(mask, kernel)
    ring = cv2.subtract(expanded, mask)
    inside_values = gray[mask > 0]
    outside_values = gray[ring > 0]
    if len(inside_values) < 20 or len(outside_values) < 20:
        return 0.0
    mean_difference = abs(float(np.mean(inside_values)) - float(np.mean(outside_values)))
    texture_difference = abs(float(np.std(inside_values)) - float(np.std(outside_values)))
    return float(np.clip((mean_difference + 0.35 * texture_difference) / 75.0, 0.0, 1.0))


def _base_features(
    quad: np.ndarray,
    edge_map: np.ndarray,
    gray: np.ndarray,
    image_area: float,
    edge_distance: np.ndarray | None = None,
    known_support: dict[str, Any] | None = None,
) -> dict[str, Any]:
    area = abs(float(cv2.contourArea(quad.astype(np.float32))))
    angles = polygon_angles(quad)
    lengths = [
        float(np.linalg.norm(quad[(index + 1) % 4] - quad[index])) for index in range(4)
    ]
    return {
        "area": area,
        "area_ratio": area / image_area,
        "angles": angles,
        "angle_score": float(
            np.mean([np.clip(1.0 - abs(angle - 90.0) / 65.0, 0.0, 1.0) for angle in angles])
        ),
        "aspect_ratio": max(lengths) / max(min(lengths), 1e-6),
        "edge_support": known_support
        or (
            _edge_support_from_distance(
                quad,
                edge_distance,
                max(2, round(min(gray.shape) * 0.006)),
            )
            if edge_distance is not None
            else calculate_edge_support(quad, edge_map)
        ),
        "foreground_contrast": foreground_contrast(quad, gray),
    }


def build_contour_candidates(
    contours: list[np.ndarray],
    edge_map: np.ndarray,
    gray: np.ndarray,
    *,
    source: str,
    min_area_ratio: float,
    max_area_ratio: float,
    min_solidity: float,
    min_rectangularity: float,
    aspect_ratio_min: float,
    aspect_ratio_max: float,
    epsilon_ratio: float,
) -> list[Candidate]:
    """Turn loose external contours into four-corner candidate records."""
    image_area = float(gray.shape[0] * gray.shape[1])
    edge_distance = cv2.distanceTransform(
        np.where(edge_map > 0, 0, 255).astype(np.uint8), cv2.DIST_L2, 3
    )
    output: list[Candidate] = []
    for contour in contours:
        contour_area = abs(float(cv2.contourArea(contour)))
        area_ratio = contour_area / image_area
        if not min_area_ratio <= area_ratio <= max_area_ratio:
            continue
        hull = cv2.convexHull(contour)
        hull_area = abs(float(cv2.contourArea(hull)))
        if hull_area <= 1e-6:
            continue
        solidity = contour_area / hull_area
        rect = cv2.minAreaRect(hull)
        rect_width, rect_height = rect[1]
        if min(rect_width, rect_height) <= 3:
            continue
        rect_area = rect_width * rect_height
        rectangularity = contour_area / max(rect_area, 1e-6)
        aspect_ratio = max(rect_width, rect_height) / min(rect_width, rect_height)
        if solidity < min_solidity or rectangularity < min_rectangularity:
            continue
        if not aspect_ratio_min <= aspect_ratio <= aspect_ratio_max:
            continue
        perimeter = float(cv2.arcLength(contour, True))
        hull_perimeter = float(cv2.arcLength(hull, True))
        approximation = cv2.approxPolyDP(hull, epsilon_ratio * hull_perimeter, True)
        if len(approximation) == 4 and cv2.isContourConvex(approximation):
            quad = sort_box_corners(approximation.reshape(4, 2)).astype(np.float64)
            corner_source = "contour_approx"
        else:
            quad = sort_box_corners(cv2.boxPoints(rect)).astype(np.float64)
            corner_source = "min_area_rect"
        angles = polygon_angles(quad)
        if not all(25.0 <= angle <= 155.0 for angle in angles):
            continue
        features = _base_features(
            quad, edge_map, gray, image_area, edge_distance=edge_distance
        )
        features.update(
            {
                "solidity": solidity,
                "rectangularity": rectangularity,
                "aspect_ratio": aspect_ratio,
                "line_structure": 0.0,
                "vanishing_score": 0.0,
            }
        )
        preliminary = (
            0.35 * features["edge_support"]["mean_support"]
            + 0.25 * min(1.0, solidity)
            + 0.25 * min(1.0, rectangularity)
            + 0.15 * features["angle_score"]
        )
        x, y, width, height = cv2.boundingRect(contour)
        output.append(
            {
                "quad": quad,
                "sources": [source],
                "source_count": 1,
                "source": source,
                "contour": contour,
                "hull": hull,
                "approx": approximation,
                "box_points": cv2.boxPoints(rect),
                "area": contour_area,
                "area_ratio": area_ratio,
                "perimeter": perimeter,
                "solidity": solidity,
                "rectangularity": rectangularity,
                "aspect_ratio": aspect_ratio,
                "center": tuple(np.mean(quad, axis=0)),
                "bounding_box": (x, y, width, height),
                "corner_source": corner_source,
                "features": features,
                "preliminary_score": float(preliminary),
                "final_score": 0.0,
                "accepted": False,
                "reject_reason": "",
            }
        )
    return output


def _line_pair_separation(first: Line, second: Line) -> float:
    angle = math.radians((first["angle"] + second["angle"]) / 2.0)
    normal = np.asarray([-math.sin(angle), math.cos(angle)])
    return abs(
        float(
            np.dot(
                np.asarray(first["center"]) - np.asarray(second["center"]),
                normal,
            )
        )
    )


def build_line_quads(
    clusters: list[dict[str, Any]],
    edge_map: np.ndarray,
    gray: np.ndarray,
    *,
    min_area_ratio: float,
    max_area_ratio: float,
    min_angle: float = 25.0,
    max_angle: float = 155.0,
    min_edge_support: float = 0.20,
    aspect_ratio_min: float = 0.60,
    aspect_ratio_max: float = 8.0,
    max_candidates: int = 120,
) -> list[Candidate]:
    """Construct convex quadrilaterals from two pairs of dominant lines."""
    height, width = gray.shape
    image_area = float(height * width)
    short_side = float(min(height, width))
    support_radius = max(2, round(short_side * 0.006))
    edge_distance = cv2.distanceTransform(
        np.where(edge_map > 0, 0, 255).astype(np.uint8), cv2.DIST_L2, 3
    )
    output: list[Candidate] = []
    for first_group, second_group in combinations(clusters[:5], 2):
        separation_angle = angle_difference(
            first_group["mean_angle"], second_group["mean_angle"]
        )
        if not 18.0 <= separation_angle <= 162.0:
            continue
        # Keep enough long lines for multiple boxes in one direction group.
        # Text strokes are already down-weighted by the line filter.
        first_lines = first_group["lines"][:8]
        second_lines = second_group["lines"][:8]
        first_pairs = [
            pair
            for pair in combinations(first_lines, 2)
            if _line_pair_separation(*pair) >= short_side * 0.055
        ]
        second_pairs = [
            pair
            for pair in combinations(second_lines, 2)
            if _line_pair_separation(*pair) >= short_side * 0.055
        ]
        first_pairs.sort(
            key=lambda pair: pair[0]["length"] + pair[1]["length"], reverse=True
        )
        second_pairs.sort(
            key=lambda pair: pair[0]["length"] + pair[1]["length"], reverse=True
        )
        first_pairs = first_pairs[:12]
        second_pairs = second_pairs[:12]
        for pair_a in first_pairs:
            for pair_b in second_pairs:
                intersections = [
                    line_intersection(pair_a[0], pair_b[0]),
                    line_intersection(pair_a[1], pair_b[0]),
                    line_intersection(pair_a[1], pair_b[1]),
                    line_intersection(pair_a[0], pair_b[1]),
                ]
                if any(point is None for point in intersections):
                    continue
                raw = np.asarray(intersections, dtype=np.float64).reshape(4, 2)
                if (
                    np.any(raw[:, 0] < -width * 0.18)
                    or np.any(raw[:, 0] > width * 1.18)
                    or np.any(raw[:, 1] < -height * 0.18)
                    or np.any(raw[:, 1] > height * 1.18)
                ):
                    continue
                quad = sort_box_corners(raw).astype(np.float64)
                polygon = quad.astype(np.float32).reshape(-1, 1, 2)
                if not cv2.isContourConvex(polygon):
                    continue
                quick_area_ratio = abs(float(cv2.contourArea(polygon))) / image_area
                if not min_area_ratio <= quick_area_ratio <= max_area_ratio:
                    continue
                quick_angles = polygon_angles(quad)
                if not all(min_angle <= angle <= max_angle for angle in quick_angles):
                    continue
                support = _edge_support_from_distance(
                    quad, edge_distance, support_radius
                )
                if support["supported_edge_count"] < 3:
                    continue
                if support["mean_support"] < min_edge_support:
                    continue
                features = _base_features(
                    quad,
                    edge_map,
                    gray,
                    image_area,
                    edge_distance=edge_distance,
                    known_support=support,
                )
                if not (
                    aspect_ratio_min
                    <= features["aspect_ratio"]
                    <= aspect_ratio_max
                ):
                    continue
                line_confidence = float(
                    np.mean(
                        [
                            line.get("weight", 1.0)
                            for line in (*pair_a, *pair_b)
                        ]
                    )
                )
                features.update(
                    {
                        "solidity": 0.65,
                        "rectangularity": 0.65,
                        "line_structure": min(1.0, 0.65 + line_confidence * 0.35),
                        "vanishing_score": 0.0,
                    }
                )
                output.append(
                    {
                        "quad": quad,
                        "sources": ["line"],
                        "source_count": 1,
                        "source": "line",
                        "contour": polygon.astype(np.int32),
                        "hull": polygon.astype(np.int32),
                        "approx": polygon.astype(np.int32),
                        "box_points": quad,
                        "area": features["area"],
                        "area_ratio": features["area_ratio"],
                        "perimeter": float(cv2.arcLength(polygon, True)),
                        "solidity": features["solidity"],
                        "rectangularity": features["rectangularity"],
                        "aspect_ratio": features["aspect_ratio"],
                        "center": tuple(np.mean(quad, axis=0)),
                        "bounding_box": cv2.boundingRect(polygon),
                        "corner_source": "line_intersections",
                        "features": features,
                        "preliminary_score": float(
                            0.45 * support["mean_support"]
                            + 0.35 * features["line_structure"]
                            + 0.20 * features["angle_score"]
                        ),
                        "final_score": 0.0,
                        "accepted": False,
                        "reject_reason": "",
                    }
                )
    output.sort(key=lambda item: item["preliminary_score"], reverse=True)
    return output[:max_candidates]


def line_structure_score(
    quad: np.ndarray, lines: list[Line], angle_tolerance: float = 12.0
) -> float:
    """Score how many quadrilateral sides are supported by long aligned lines."""
    corners = np.asarray(quad, dtype=np.float64)
    mean_edge = float(
        np.mean(
            [
                np.linalg.norm(corners[(index + 1) % 4] - corners[index])
                for index in range(4)
            ]
        )
    )
    scores: list[float] = []
    for index in range(4):
        start = corners[index]
        end = corners[(index + 1) % 4]
        vector = end - start
        edge_length = max(float(np.linalg.norm(vector)), 1e-6)
        edge_angle = math.degrees(math.atan2(vector[1], vector[0])) % 180.0
        normal_distance_limit = max(8.0, mean_edge * 0.055)
        best = 0.0
        for line in lines:
            if angle_difference(edge_angle, line["angle"]) > angle_tolerance:
                continue
            center = np.asarray(line["center"], dtype=np.float64)
            distance = abs(float(vector[0] * (start[1] - center[1]) - (start[0] - center[0]) * vector[1])) / edge_length
            if distance > normal_distance_limit:
                continue
            direction = vector / edge_length
            projection = float(np.dot(center - start, direction))
            if not -line["length"] * 0.5 <= projection <= edge_length + line["length"] * 0.5:
                continue
            best = max(
                best,
                min(1.0, line["length"] / edge_length) * line.get("weight", 1.0),
            )
        scores.append(best)
    return float(np.mean(scores))


def vanishing_consistency_score(
    quad: np.ndarray,
    clusters: list[dict[str, Any]],
    vanishing_points: list[dict[str, Any]],
) -> float:
    """Evaluate perspective or parallel consistency against dominant directions."""
    corners = np.asarray(quad, dtype=np.float64)
    edge_angles = []
    for index in range(4):
        vector = corners[(index + 1) % 4] - corners[index]
        edge_angles.append(math.degrees(math.atan2(vector[1], vector[0])) % 180.0)
    pair_scores: list[float] = []
    pair_means: list[float] = []
    for first, opposite in ((0, 2), (1, 3)):
        difference = angle_difference(edge_angles[first], edge_angles[opposite])
        parallel_score = max(0.0, 1.0 - difference / 18.0)
        pair_mean = (edge_angles[first] + edge_angles[opposite]) / 2.0 % 180.0
        pair_means.append(pair_mean)
        if clusters:
            matches = [
                max(0.0, 1.0 - angle_difference(pair_mean, cluster["mean_angle"]) / 20.0)
                * vanishing_points[index]["confidence"]
                for index, cluster in enumerate(clusters)
                if index < len(vanishing_points)
            ]
            vp_match = max(matches, default=0.0)
        else:
            vp_match = 0.0
        pair_scores.append(max(parallel_score, vp_match))
    direction_separation = angle_difference(pair_means[0], pair_means[1])
    separation_score = float(np.clip(direction_separation / 35.0, 0.0, 1.0))
    return float(np.mean(pair_scores) * 0.8 + separation_score * 0.2)
