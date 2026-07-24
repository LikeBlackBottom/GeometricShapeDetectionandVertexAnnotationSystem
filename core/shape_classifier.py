"""Rule-based geometric shape classification."""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from utils.geometry import polygon_angles


@dataclass(frozen=True)
class Classification:
    """Shape classification result."""

    shape_type: str
    shape_name: str
    display_name: str
    circularity: float


SHAPE_NAMES = {
    "triangle": ("三角形", "Triangle"),
    "rectangle": ("矩形", "Rectangle"),
    "square": ("正方形", "Square"),
    "pentagon": ("五边形", "Pentagon"),
    "hexagon": ("六边形", "Hexagon"),
    "circle": ("圆形", "Circle"),
    "polygon": ("多边形", "Polygon"),
    "irregular": ("不规则图形", "Irregular"),
}


def _is_square(vertices: np.ndarray) -> bool:
    sides = [
        float(np.linalg.norm(vertices[(index + 1) % 4] - vertices[index]))
        for index in range(4)
    ]
    if min(sides) <= 1e-6:
        return False
    side_ratio = max(sides) / min(sides)
    angles = polygon_angles(vertices)
    rect = cv2.minAreaRect(vertices.astype(np.float32))
    width, height = rect[1]
    aspect = max(width, height) / max(min(width, height), 1e-6)
    return side_ratio <= 1.12 and aspect <= 1.12 and all(78 <= angle <= 102 for angle in angles)


def _is_rectangle(vertices: np.ndarray) -> bool:
    angles = polygon_angles(vertices)
    return all(72 <= angle <= 108 for angle in angles)


def classify_shape(
    vertices: np.ndarray,
    area: float,
    perimeter: float,
    circularity_threshold: float = 0.82,
) -> Classification:
    """Classify one closed contour using vertices, angles and circularity."""
    count = len(vertices)
    circularity = 4.0 * math.pi * area / (perimeter * perimeter) if perimeter > 0 else 0.0

    if count >= 7 and circularity >= circularity_threshold:
        shape_type = "circle"
    elif count == 3:
        shape_type = "triangle"
    elif count == 4:
        if _is_square(vertices):
            shape_type = "square"
        elif _is_rectangle(vertices):
            shape_type = "rectangle"
        else:
            shape_type = "irregular"
    elif count == 5:
        shape_type = "pentagon"
    elif count == 6:
        shape_type = "hexagon"
    elif 7 <= count <= 10:
        shape_type = "polygon"
    else:
        shape_type = "irregular"

    chinese, english = SHAPE_NAMES[shape_type]
    return Classification(shape_type, chinese, english, circularity)
