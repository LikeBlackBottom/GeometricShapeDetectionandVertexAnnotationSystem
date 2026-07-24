"""Stable polygon vertex ordering."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def sort_vertices_clockwise(points: Iterable[Iterable[float]]) -> np.ndarray:
    """Return clockwise vertices, starting at the top-most then left-most point.

    Image coordinates are used (positive Y points downward), so increasing
    ``atan2`` angles form a clockwise traversal.
    """
    vertices = np.asarray(list(points), dtype=np.float64).reshape(-1, 2)
    if len(vertices) == 0:
        return np.empty((0, 2), dtype=np.int32)
    center = vertices.mean(axis=0)
    angles = np.array(
        [math.atan2(point[1] - center[1], point[0] - center[0]) for point in vertices]
    )
    ordered = vertices[np.argsort(angles, kind="stable")]
    start = min(range(len(ordered)), key=lambda index: (ordered[index, 1], ordered[index, 0]))
    ordered = np.roll(ordered, -start, axis=0)
    return np.rint(ordered).astype(np.int32)


def sort_box_corners(points: Iterable[Iterable[float]]) -> np.ndarray:
    """Sort four box corners clockwise as top-left, top-right, bottom-right, bottom-left."""
    vertices = np.asarray(list(points), dtype=np.float64).reshape(-1, 2)
    if len(vertices) != 4:
        raise ValueError("包装盒角点必须恰好为 4 个。")
    center = vertices.mean(axis=0)
    angles = np.arctan2(vertices[:, 1] - center[1], vertices[:, 0] - center[0])
    ordered = vertices[np.argsort(angles, kind="stable")]
    start = min(
        range(4),
        key=lambda index: (
            ordered[index, 0] + ordered[index, 1],
            ordered[index, 1],
            ordered[index, 0],
        ),
    )
    return np.rint(np.roll(ordered, -start, axis=0)).astype(np.int32)
