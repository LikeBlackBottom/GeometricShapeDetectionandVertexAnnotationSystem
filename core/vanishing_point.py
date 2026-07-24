"""Robust 2D vanishing-point estimates for line direction groups."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from core.line_detector import Line, angle_difference


VanishingPoint = dict[str, Any]


def line_intersection(first: Line, second: Line) -> tuple[float, float] | None:
    """Intersect two infinite 2D lines, returning None when near parallel."""
    p = np.asarray(first["p1"], dtype=np.float64)
    r = np.asarray(first["p2"], dtype=np.float64) - p
    q = np.asarray(second["p1"], dtype=np.float64)
    s = np.asarray(second["p2"], dtype=np.float64) - q
    denominator = float(r[0] * s[1] - r[1] * s[0])
    scale = max(float(np.linalg.norm(r) * np.linalg.norm(s)), 1e-6)
    if abs(denominator) / scale < math.sin(math.radians(0.7)):
        return None
    delta = q - p
    t = float((delta[0] * s[1] - delta[1] * s[0]) / denominator)
    point = p + t * r
    if not np.all(np.isfinite(point)):
        return None
    return float(point[0]), float(point[1])


def _line_ray_residual(line: Line, point: np.ndarray) -> float:
    center = np.asarray(line["center"], dtype=np.float64)
    ray = point - center
    if np.linalg.norm(ray) <= 1e-6:
        return 90.0
    angle = math.degrees(math.atan2(ray[1], ray[0])) % 180.0
    return angle_difference(line["angle"], angle)


def estimate_vanishing_point(
    cluster: dict[str, Any],
    image_shape: tuple[int, int],
    ransac_iterations: int = 300,
    inlier_angle_threshold: float = 5.0,
    allow_infinite_like: bool = True,
) -> VanishingPoint:
    """Estimate a finite VP or report a near-parallel (infinite-like) group."""
    lines: list[Line] = cluster["lines"]
    intersections: list[tuple[float, float]] = []
    for first_index in range(len(lines)):
        for second_index in range(first_index + 1, len(lines)):
            intersection = line_intersection(lines[first_index], lines[second_index])
            if intersection is not None:
                intersections.append(intersection)

    pair_differences = [
        angle_difference(lines[first]["angle"], lines[second]["angle"])
        for first in range(len(lines))
        for second in range(first + 1, len(lines))
    ]
    median_difference = float(np.median(pair_differences)) if pair_differences else 0.0
    if len(intersections) < 2 or median_difference < 1.5:
        confidence = float(
            min(1.0, len(lines) / 5.0)
            * max(0.0, 1.0 - median_difference / max(inlier_angle_threshold, 1e-6))
        )
        return {
            "point": None,
            "support_count": len(lines),
            "confidence": confidence if allow_infinite_like else confidence * 0.5,
            "is_infinite_like": True,
            "group_id": cluster["group_id"],
        }

    points = np.asarray(intersections, dtype=np.float64)
    height, width = image_shape
    image_diagonal = math.hypot(width, height)
    # Discard wildly unstable crossings while still allowing off-image VPs.
    finite_mask = np.linalg.norm(points - np.array([width / 2, height / 2]), axis=1) < (
        image_diagonal * 80
    )
    points = points[finite_mask]
    if len(points) == 0:
        return {
            "point": None,
            "support_count": len(lines),
            "confidence": min(1.0, len(lines) / 5.0),
            "is_infinite_like": True,
            "group_id": cluster["group_id"],
        }

    rng = np.random.default_rng(20260726 + int(cluster["group_id"]))
    sample_count = min(ransac_iterations, max(1, len(points) * 4))
    indices = rng.integers(0, len(points), size=sample_count)
    best_point = points[0]
    best_support: list[int] = []
    for index in indices:
        proposal = points[index]
        support = [
            line_index
            for line_index, line in enumerate(lines)
            if _line_ray_residual(line, proposal) <= inlier_angle_threshold
        ]
        if len(support) > len(best_support):
            best_point = proposal
            best_support = support
    if best_support:
        supporting_intersections = [
            point
            for point in points
            if sum(
                _line_ray_residual(lines[index], point) <= inlier_angle_threshold
                for index in best_support
            )
            >= max(2, len(best_support) // 2)
        ]
        if supporting_intersections:
            best_point = np.median(np.asarray(supporting_intersections), axis=0)
    distance = float(
        np.linalg.norm(best_point - np.asarray([width / 2.0, height / 2.0]))
    )
    is_infinite_like = distance > image_diagonal * 12.0
    confidence = float(
        min(1.0, len(best_support) / max(2, len(lines)))
        * min(1.0, len(lines) / 4.0)
    )
    return {
        "point": (float(best_point[0]), float(best_point[1])),
        "support_count": len(best_support),
        "confidence": confidence,
        "is_infinite_like": is_infinite_like,
        "group_id": cluster["group_id"],
    }


def estimate_all_vanishing_points(
    clusters: list[dict[str, Any]],
    image_shape: tuple[int, int],
    ransac_iterations: int = 300,
    inlier_angle_threshold: float = 5.0,
) -> list[VanishingPoint]:
    """Estimate one vanishing representation per direction cluster."""
    return [
        estimate_vanishing_point(
            cluster,
            image_shape,
            ransac_iterations,
            inlier_angle_threshold,
            allow_infinite_like=True,
        )
        for cluster in clusters
    ]
