"""Image scaling and robust foreground extraction."""

from __future__ import annotations

import cv2
import numpy as np


def resize_for_detection(image: np.ndarray, max_side: int = 2000) -> tuple[np.ndarray, float]:
    """Limit the longest image side and return the processing scale."""
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale == 1.0:
        return image.copy(), scale
    resized = cv2.resize(
        image,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def _binary_mask(gray: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.concatenate((mask[0], mask[-1], mask[:, 0], mask[:, -1]))
    if float(np.mean(border)) > 127:
        mask = cv2.bitwise_not(mask)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)


def _edge_mask(gray: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    median = float(np.median(blurred))
    lower = int(max(0, 0.66 * median))
    upper = int(min(255, max(lower + 30, 1.33 * median)))
    edges = cv2.Canny(blurred, lower, upper)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)


def preprocess(image: np.ndarray, mode: str = "auto") -> np.ndarray:
    """Build a contour mask in automatic, edge or binary mode."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if mode == "edge":
        return _edge_mask(gray)
    if mode == "binary":
        return _binary_mask(gray)
    if mode != "auto":
        raise ValueError(f"未知检测模式：{mode}")
    binary = _binary_mask(gray)
    edges = _edge_mask(gray)
    return cv2.bitwise_or(binary, edges)


def preprocess_package(image: np.ndarray) -> np.ndarray:
    """Build a coarse edge mask suited to printed outer packaging.

    Bilateral and strong Gaussian filtering suppress wood grain, text and
    printed decoration before Canny. A 7x7 closing kernel reconnects small
    gaps along the outer box boundary.
    """
    denoised = cv2.bilateralFilter(image, 11, 90, 90)
    gray = cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (9, 9), 1.8)
    median = float(np.median(gray))
    lower = int(max(20, 0.55 * median))
    upper = int(min(255, max(lower + 45, 1.25 * median)))
    edges = cv2.Canny(gray, lower, upper, L2gradient=True)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
