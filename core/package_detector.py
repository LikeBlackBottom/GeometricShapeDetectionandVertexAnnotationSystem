"""Outer-package candidate extraction, scoring and overlap suppression."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from core.vertex_sorter import sort_box_corners
from utils.geometry import polygon_angles, quadrilateral_iou


@dataclass
class PackageCandidate:
    """Measured outer-packaging contour in processing-image coordinates."""

    contour: np.ndarray
    corners: np.ndarray
    area: float
    perimeter: float
    solidity: float
    rectangularity: float
    aspect_ratio: float
    angles: list[float]
    score: float
    corner_source: str


def _score_candidate(
    area_ratio: float,
    max_area_ratio: float,
    solidity: float,
    rectangularity: float,
    angles: list[float],
) -> float:
    """Combine normalized area, fill quality and right-angle quality."""
    area_score = min(1.0, area_ratio / max(max_area_ratio * 0.45, 1e-6))
    solidity_score = float(np.clip((solidity - 0.75) / 0.25, 0.0, 1.0))
    rectangle_score = float(np.clip((rectangularity - 0.50) / 0.50, 0.0, 1.0))
    angle_score = float(
        np.mean([np.clip(1.0 - abs(angle - 90.0) / 30.0, 0.0, 1.0) for angle in angles])
    )
    return (
        0.25 * area_score
        + 0.27 * rectangle_score
        + 0.23 * solidity_score
        + 0.25 * angle_score
    )


def extract_package_candidates(
    contours: list[np.ndarray],
    image_shape: tuple[int, int],
    *,
    min_area_ratio: float,
    max_area_ratio: float,
    min_solidity: float,
    min_rectangularity: float,
    min_aspect_ratio: float,
    max_aspect_ratio: float,
    min_angle: float,
    max_angle: float,
    epsilon_ratio: float,
) -> list[PackageCandidate]:
    """Measure and filter packaging-like external contours."""
    height, width = image_shape
    image_area = float(height * width)
    candidates: list[PackageCandidate] = []

    for contour in contours:
        area = abs(float(cv2.contourArea(contour)))
        area_ratio = area / image_area
        if not min_area_ratio <= area_ratio <= max_area_ratio:
            continue
        perimeter = float(cv2.arcLength(contour, True))
        if perimeter <= 20:
            continue
        hull = cv2.convexHull(contour)
        hull_area = abs(float(cv2.contourArea(hull)))
        if hull_area <= 1e-6:
            continue
        solidity = area / hull_area
        rotated_rect = cv2.minAreaRect(hull)
        rect_width, rect_height = rotated_rect[1]
        short_side = min(rect_width, rect_height)
        long_side = max(rect_width, rect_height)
        if short_side <= 4:
            continue
        rect_area = rect_width * rect_height
        rectangularity = area / rect_area if rect_area > 1e-6 else 0.0
        aspect_ratio = long_side / short_side
        if solidity < min_solidity or rectangularity < min_rectangularity:
            continue
        if not min_aspect_ratio <= aspect_ratio <= max_aspect_ratio:
            continue

        hull_perimeter = float(cv2.arcLength(hull, True))
        approximation = cv2.approxPolyDP(hull, epsilon_ratio * hull_perimeter, True)
        corner_source = "convex_hull"
        if len(approximation) == 4 and cv2.isContourConvex(approximation):
            corners = sort_box_corners(approximation.reshape(4, 2))
            approx_angles = polygon_angles(corners)
            if not all(min_angle <= angle <= max_angle for angle in approx_angles):
                corners = sort_box_corners(cv2.boxPoints(rotated_rect))
                corner_source = "min_area_rect"
        else:
            corners = sort_box_corners(cv2.boxPoints(rotated_rect))
            corner_source = "min_area_rect"

        angles = polygon_angles(corners)
        if not all(min_angle <= angle <= max_angle for angle in angles):
            continue
        score = _score_candidate(
            area_ratio, max_area_ratio, solidity, rectangularity, angles
        )
        candidates.append(
            PackageCandidate(
                contour=contour,
                corners=corners,
                area=area,
                perimeter=perimeter,
                solidity=solidity,
                rectangularity=rectangularity,
                aspect_ratio=aspect_ratio,
                angles=angles,
                score=score,
                corner_source=corner_source,
            )
        )
    return candidates


def suppress_overlaps(
    candidates: list[PackageCandidate], iou_threshold: float, max_targets: int
) -> list[PackageCandidate]:
    """Keep the highest-scoring candidate from each overlapping group."""
    accepted: list[PackageCandidate] = []
    for candidate in sorted(candidates, key=lambda item: item.score, reverse=True):
        if any(
            quadrilateral_iou(candidate.corners, existing.corners) > iou_threshold
            for existing in accepted
        ):
            continue
        accepted.append(candidate)
        if len(accepted) >= max_targets:
            break
    return accepted
