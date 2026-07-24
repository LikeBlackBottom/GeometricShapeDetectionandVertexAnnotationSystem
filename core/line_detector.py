"""Long-line detection, filtering and collinear fragment merging."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


Line = dict[str, Any]


def normalize_angle(angle_degrees: float) -> float:
    """Normalize an undirected line angle to [0, 180)."""
    return angle_degrees % 180.0


def angle_difference(first: float, second: float) -> float:
    """Return the smallest undirected angular difference in degrees."""
    difference = abs(normalize_angle(first) - normalize_angle(second))
    return min(difference, 180.0 - difference)


def _make_line(x1: float, y1: float, x2: float, y2: float, source: str) -> Line:
    dx, dy = x2 - x1, y2 - y1
    length = float(math.hypot(dx, dy))
    return {
        "p1": (float(x1), float(y1)),
        "p2": (float(x2), float(y2)),
        "length": length,
        "angle": normalize_angle(math.degrees(math.atan2(dy, dx))),
        "center": ((float(x1) + float(x2)) / 2.0, (float(y1) + float(y2)) / 2.0),
        "source": source,
        "weight": 1.0,
    }


def detect_line_segments(edge_map: np.ndarray) -> tuple[list[Line], str]:
    """Detect line segments with LSD, falling back to probabilistic Hough."""
    lines: list[Line] = []
    try:
        detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        detected = detector.detect(edge_map)[0]
        if detected is not None:
            for segment in detected.reshape(-1, 4):
                lines.append(_make_line(*map(float, segment), source="lsd"))
        return lines, "lsd"
    except (AttributeError, cv2.error):
        height, width = edge_map.shape[:2]
        detected = cv2.HoughLinesP(
            edge_map,
            1,
            np.pi / 180.0,
            threshold=max(25, min(height, width) // 20),
            minLineLength=max(20, min(height, width) // 25),
            maxLineGap=max(8, min(height, width) // 80),
        )
        if detected is not None:
            for segment in detected.reshape(-1, 4):
                lines.append(_make_line(*map(float, segment), source="hough"))
        return lines, "hough"


def filter_line_segments(
    lines: list[Line],
    image_shape: tuple[int, int],
    min_length_ratio: float = 0.04,
    max_lines: int = 250,
) -> list[Line]:
    """Remove short print strokes and down-weight dense/background lines."""
    height, width = image_shape
    short_side = float(min(height, width))
    minimum_length = short_side * min_length_ratio
    retained = [dict(line) for line in lines if line["length"] >= minimum_length]
    if not retained:
        return []

    centers = np.asarray([line["center"] for line in retained], dtype=np.float64)
    density_radius = short_side * 0.075
    for index, line in enumerate(retained):
        distances = np.linalg.norm(centers - centers[index], axis=1)
        local_density = int(np.count_nonzero(distances < density_radius)) - 1
        length_score = min(1.0, line["length"] / max(short_side * 0.18, 1.0))
        density_penalty = 1.0 / (1.0 + max(0, local_density - 8) * 0.08)
        x1, y1 = line["p1"]
        x2, y2 = line["p2"]
        border_margin = short_side * 0.015
        near_border = (
            max(x1, x2) < border_margin
            or min(x1, x2) > width - border_margin
            or max(y1, y2) < border_margin
            or min(y1, y2) > height - border_margin
        )
        spans_most_image = line["length"] > max(width, height) * 0.80
        background_penalty = 0.45 if near_border and spans_most_image else 1.0
        line["local_density"] = local_density
        line["weight"] = float(length_score * density_penalty * background_penalty)
    retained.sort(key=lambda item: item["length"] * item["weight"], reverse=True)
    return retained[:max_lines]


def _point_line_distance(point: tuple[float, float], line: Line) -> float:
    start = np.asarray(line["p1"], dtype=np.float64)
    end = np.asarray(line["p2"], dtype=np.float64)
    target = np.asarray(point, dtype=np.float64)
    direction = end - start
    denominator = float(np.linalg.norm(direction))
    if denominator <= 1e-6:
        return float("inf")
    delta = target - start
    cross = float(direction[0] * delta[1] - direction[1] * delta[0])
    return abs(cross) / denominator


def _try_merge(
    first: Line,
    second: Line,
    angle_tolerance: float,
    distance_tolerance: float,
    gap_tolerance: float,
) -> Line | None:
    if angle_difference(first["angle"], second["angle"]) > angle_tolerance:
        return None
    if max(
        _point_line_distance(second["p1"], first),
        _point_line_distance(second["p2"], first),
    ) > distance_tolerance:
        return None
    direction = np.asarray(first["p2"], dtype=np.float64) - np.asarray(
        first["p1"], dtype=np.float64
    )
    direction /= max(float(np.linalg.norm(direction)), 1e-6)
    origin = np.asarray(first["p1"], dtype=np.float64)
    first_projection = sorted(
        [0.0, float(np.dot(np.asarray(first["p2"]) - origin, direction))]
    )
    second_projection = sorted(
        [
            float(np.dot(np.asarray(second["p1"]) - origin, direction)),
            float(np.dot(np.asarray(second["p2"]) - origin, direction)),
        ]
    )
    gap = max(
        first_projection[0] - second_projection[1],
        second_projection[0] - first_projection[1],
        0.0,
    )
    if gap > gap_tolerance:
        return None
    endpoints = np.asarray(
        [first["p1"], first["p2"], second["p1"], second["p2"]], dtype=np.float64
    )
    projections = (endpoints - origin) @ direction
    start = origin + direction * float(projections.min())
    end = origin + direction * float(projections.max())
    merged = _make_line(*start, *end, source=f"{first['source']}+merged")
    merged["weight"] = max(float(first["weight"]), float(second["weight"]))
    merged["local_density"] = min(
        int(first.get("local_density", 0)), int(second.get("local_density", 0))
    )
    return merged


def merge_collinear_lines(
    lines: list[Line],
    image_shape: tuple[int, int],
    angle_tolerance: float = 10.0,
    distance_tolerance: float = 15.0,
) -> list[Line]:
    """Merge nearby collinear fragments into longer structural edges."""
    short_side = float(min(image_shape))
    scaled_distance = max(4.0, distance_tolerance * short_side / 1000.0)
    gap_tolerance = max(scaled_distance * 3.0, short_side * 0.025)
    pending = sorted((dict(line) for line in lines), key=lambda item: item["length"], reverse=True)
    merged_lines: list[Line] = []
    while pending:
        current = pending.pop(0)
        changed = True
        while changed:
            changed = False
            for index, other in enumerate(pending):
                merged = _try_merge(
                    current,
                    other,
                    angle_tolerance,
                    scaled_distance,
                    gap_tolerance,
                )
                if merged is not None:
                    current = merged
                    pending.pop(index)
                    changed = True
                    break
        merged_lines.append(current)
    merged_lines.sort(key=lambda item: item["length"] * item["weight"], reverse=True)
    return merged_lines
