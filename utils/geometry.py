"""Geometry helper functions."""

from __future__ import annotations

import math

import cv2
import numpy as np


def polygon_angles(points: np.ndarray) -> list[float]:
    """Return interior angles in degrees for an ordered polygon."""
    vertices = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    angles: list[float] = []
    for index, current in enumerate(vertices):
        previous = vertices[index - 1] - current
        following = vertices[(index + 1) % len(vertices)] - current
        denominator = np.linalg.norm(previous) * np.linalg.norm(following)
        if denominator <= 1e-9:
            angles.append(0.0)
            continue
        cosine = float(np.clip(np.dot(previous, following) / denominator, -1.0, 1.0))
        angles.append(math.degrees(math.acos(cosine)))
    return angles


def bounding_box_iou(first: tuple[int, int, int, int], second: tuple[int, int, int, int]) -> float:
    """Calculate intersection-over-union for two OpenCV-style bounding boxes."""
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    left, top = max(ax, bx), max(ay, by)
    right, bottom = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    intersection = max(0, right - left) * max(0, bottom - top)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union else 0.0


def contour_center(contour: np.ndarray) -> tuple[int, int]:
    """Return the moment centroid, falling back to the bounding-box center."""
    moments = cv2.moments(contour)
    if abs(moments["m00"]) > 1e-9:
        return int(round(moments["m10"] / moments["m00"])), int(
            round(moments["m01"] / moments["m00"])
        )
    x, y, width, height = cv2.boundingRect(contour)
    return x + width // 2, y + height // 2


def quadrilateral_iou(first: np.ndarray, second: np.ndarray) -> float:
    """Calculate IoU between two convex four-corner polygons."""
    polygon_a = np.asarray(first, dtype=np.float32).reshape(-1, 2)
    polygon_b = np.asarray(second, dtype=np.float32).reshape(-1, 2)
    area_a = abs(float(cv2.contourArea(polygon_a)))
    area_b = abs(float(cv2.contourArea(polygon_b)))
    if area_a <= 1e-6 or area_b <= 1e-6:
        return 0.0
    intersection, _ = cv2.intersectConvexConvex(polygon_a, polygon_b)
    union = area_a + area_b - float(intersection)
    return float(intersection) / union if union > 1e-6 else 0.0


def quadrilateral_overlap_min(first: np.ndarray, second: np.ndarray) -> float:
    """Return intersection divided by the smaller polygon area."""
    polygon_a = np.asarray(first, dtype=np.float32).reshape(-1, 2)
    polygon_b = np.asarray(second, dtype=np.float32).reshape(-1, 2)
    area_a = abs(float(cv2.contourArea(polygon_a)))
    area_b = abs(float(cv2.contourArea(polygon_b)))
    if min(area_a, area_b) <= 1e-6:
        return 0.0
    intersection, _ = cv2.intersectConvexConvex(polygon_a, polygon_b)
    return float(intersection) / min(area_a, area_b)
