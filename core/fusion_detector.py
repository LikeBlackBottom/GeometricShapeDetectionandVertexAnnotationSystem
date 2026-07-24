"""Contour + line + vanishing-consistency packaging detection pipeline."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from core.candidate_deduplicator import deduplicate_candidates
from core.candidate_fusion import fuse_candidates, score_candidates
from core.line_cluster import cluster_line_directions
from core.line_detector import (
    angle_difference,
    detect_line_segments,
    filter_line_segments,
    merge_collinear_lines,
)
from core.preprocessing import preprocess_package, resize_for_detection
from core.quad_builder import build_contour_candidates, build_line_quads
from core.vanishing_point import estimate_all_vanishing_points


CLUSTER_COLORS = [
    (60, 80, 240),
    (70, 210, 80),
    (240, 130, 40),
    (30, 220, 230),
    (210, 70, 200),
]


def _expand_color_seeds(
    color_candidates: list[dict[str, Any]],
    lines: list[dict[str, Any]],
    edge_map: np.ndarray,
    gray: np.ndarray,
    contour_kwargs: dict[str, Any],
) -> list[dict[str, Any]]:
    """Expand colored package regions to nearby aligned outer line endpoints."""
    height, width = gray.shape
    expanded_contours: list[np.ndarray] = []
    for candidate in color_candidates:
        quad = np.asarray(candidate["quad"], dtype=np.float64)
        x, y, box_width, box_height = candidate["bounding_box"]
        margin_x = box_width * 0.45
        margin_y = box_height * 0.55
        left = max(0.0, x - margin_x)
        right = min(float(width), x + box_width + margin_x)
        top = max(0.0, y - margin_y)
        bottom = min(float(height), y + box_height + margin_y)
        edge_angles = []
        for index in range(4):
            vector = quad[(index + 1) % 4] - quad[index]
            edge_angles.append(
                float(np.degrees(np.arctan2(vector[1], vector[0])) % 180.0)
            )
        points = [point for point in quad]
        minimum_structural_length = max(12.0, min(box_width, box_height) * 0.22)
        for line in lines:
            center_x, center_y = line["center"]
            if not (left <= center_x <= right and top <= center_y <= bottom):
                continue
            if line["length"] < minimum_structural_length:
                continue
            if min(
                angle_difference(line["angle"], edge_angle)
                for edge_angle in edge_angles
            ) > 14.0:
                continue
            for endpoint in (line["p1"], line["p2"]):
                if (
                    left - margin_x * 0.2
                    <= endpoint[0]
                    <= right + margin_x * 0.2
                    and top - margin_y * 0.2
                    <= endpoint[1]
                    <= bottom + margin_y * 0.2
                ):
                    points.append(np.asarray(endpoint, dtype=np.float64))
        if len(points) < 7:
            continue
        hull = cv2.convexHull(
            np.rint(np.asarray(points)).astype(np.int32).reshape(-1, 1, 2)
        )
        hull_area = abs(float(cv2.contourArea(hull)))
        if not (
            candidate["area"] * 1.12
            <= hull_area
            <= candidate["area"] * 3.8
        ):
            continue
        expanded_contours.append(hull)
    return build_contour_candidates(
        expanded_contours,
        edge_map,
        gray,
        source="color_expanded",
        **contour_kwargs,
    )


def _preprocess_branches(
    image: np.ndarray,
    gaussian_kernel: int,
    canny_sigma: float,
    morph_kernel: int,
    close_iterations: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    kernel_size = max(3, gaussian_kernel | 1)
    blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
    median = float(np.median(gray))
    lower = int(max(10, (1.0 - canny_sigma) * median))
    upper = int(min(255, max(lower + 35, (1.0 + canny_sigma) * median)))
    canny = cv2.Canny(gray, lower, upper, L2gradient=True)
    low_canny = cv2.Canny(
        gray,
        max(10, round(lower * 0.48)),
        max(60, round(upper * 0.72)),
        L2gradient=True,
    )
    canny = cv2.bitwise_or(canny, low_canny)
    morphology_size = max(3, morph_kernel | 1)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (morphology_size, morphology_size)
    )
    canny = cv2.morphologyEx(
        canny, cv2.MORPH_CLOSE, kernel, iterations=close_iterations
    )
    _, binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    border = np.concatenate((binary[0], binary[-1], binary[:, 0], binary[:, -1]))
    if float(np.mean(border)) > 127.0:
        binary = cv2.bitwise_not(binary)
    binary = cv2.morphologyEx(
        binary, cv2.MORPH_CLOSE, kernel, iterations=close_iterations
    )
    return gray, canny, binary


def _draw_lines(
    image: np.ndarray,
    lines: list[dict[str, Any]],
    use_clusters: bool = False,
) -> np.ndarray:
    canvas = image.copy()
    for line in lines:
        group_id = int(line.get("group_id", 0))
        color = (
            CLUSTER_COLORS[group_id % len(CLUSTER_COLORS)]
            if use_clusters
            else (50, 220, 255)
        )
        p1 = tuple(np.rint(line["p1"]).astype(int))
        p2 = tuple(np.rint(line["p2"]).astype(int))
        cv2.line(canvas, p1, p2, color, 2, cv2.LINE_AA)
    return canvas


def _draw_vanishing_points(
    image: np.ndarray,
    vanishing_points: list[dict[str, Any]],
) -> np.ndarray:
    canvas = image.copy()
    height, width = canvas.shape[:2]
    for vp in vanishing_points:
        color = CLUSTER_COLORS[int(vp["group_id"]) % len(CLUSTER_COLORS)]
        point = vp["point"]
        label = (
            f"G{vp['group_id']} parallel {vp['confidence']:.2f}"
            if vp["is_infinite_like"]
            else f"G{vp['group_id']} VP {vp['confidence']:.2f}"
        )
        y = 28 + int(vp["group_id"]) * 26
        cv2.putText(
            canvas,
            label,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )
        if point is not None and 0 <= point[0] < width and 0 <= point[1] < height:
            cv2.drawMarker(
                canvas,
                (round(point[0]), round(point[1])),
                color,
                cv2.MARKER_CROSS,
                24,
                3,
            )
    return canvas


def _draw_candidates(
    image: np.ndarray,
    candidates: list[dict[str, Any]],
    *,
    show_rejected: bool = True,
) -> np.ndarray:
    canvas = image.copy()
    for candidate in candidates:
        if not show_rejected and not candidate.get("accepted", False):
            continue
        quad = np.rint(candidate["quad"]).astype(np.int32).reshape(-1, 1, 2)
        accepted = bool(candidate.get("accepted", False))
        color = (60, 220, 80) if accepted else (60, 160, 240)
        cv2.polylines(canvas, [quad], True, color, 2, cv2.LINE_AA)
        anchor = tuple(quad.reshape(-1, 2)[0])
        label = f"C{candidate.get('candidate_id', '?')} {candidate.get('final_score', candidate['preliminary_score']):.2f}"
        cv2.putText(
            canvas,
            label,
            (int(anchor[0]), max(20, int(anchor[1]) - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    return canvas


def _candidate_debug_rows(
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for candidate in candidates:
        features = candidate["features"]
        rows.append(
            {
                "candidate_id": candidate.get("candidate_id", 0),
                "source": "+".join(candidate["sources"]),
                "area_ratio": candidate["area_ratio"],
                "solidity": candidate["solidity"],
                "rectangularity": candidate["rectangularity"],
                "edge_support": features["edge_support"]["mean_support"],
                "line_structure": features["line_structure"],
                "vanishing_score": features["vanishing_score"],
                "angle_score": features["angle_score"],
                "foreground_contrast": features["foreground_contrast"],
                "source_count": candidate["source_count"],
                "final_score": candidate["final_score"],
                "accepted": candidate["accepted"],
                "reject_reason": candidate["reject_reason"],
            }
        )
    return rows


def run_fusion_pipeline(
    original: np.ndarray, config: Any
) -> tuple[list[dict[str, Any]], dict[str, Any], float]:
    """Run the complete fusion pipeline in processing-image coordinates."""
    processing, scale = resize_for_detection(original, config.max_processing_side)
    gray, canny, binary = _preprocess_branches(
        processing,
        config.gaussian_kernel,
        config.canny_sigma,
        config.morph_kernel,
        config.close_iterations,
    )
    canny_contours, _ = cv2.findContours(
        canny, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    binary_contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    strong_edges = preprocess_package(processing)
    strong_contours, _ = cv2.findContours(
        strong_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    contour_kwargs = {
        "min_area_ratio": config.min_area_ratio,
        "max_area_ratio": config.max_area_ratio,
        "min_solidity": config.fusion_min_solidity,
        "min_rectangularity": config.fusion_min_rectangularity,
        "aspect_ratio_min": config.fusion_aspect_ratio_min,
        "aspect_ratio_max": config.fusion_aspect_ratio_max,
        "epsilon_ratio": config.epsilon_ratio,
    }
    canny_candidates = build_contour_candidates(
        canny_contours, canny, gray, source="contour_canny", **contour_kwargs
    )
    binary_candidates = build_contour_candidates(
        binary_contours, canny, gray, source="otsu", **contour_kwargs
    )
    strong_candidates = build_contour_candidates(
        strong_contours, canny, gray, source="strong_edge", **contour_kwargs
    )
    hsv = cv2.cvtColor(processing, cv2.COLOR_BGR2HSV)
    hue, saturation = hsv[:, :, 0], hsv[:, :, 1]
    saturation_threshold, _ = cv2.threshold(
        saturation, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    # Exclude strongly blue/cyan background surfaces (common table mats)
    # while retaining red, yellow and green package panels.
    non_blue_hue = (hue < 90) | (hue > 140)
    color_mask = np.where(
        (saturation >= max(35.0, float(saturation_threshold))) & non_blue_hue,
        255,
        0,
    ).astype(np.uint8)
    color_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    color_mask = cv2.morphologyEx(
        color_mask, cv2.MORPH_CLOSE, color_kernel, iterations=2
    )
    color_contours, _ = cv2.findContours(
        color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    color_candidates = build_contour_candidates(
        color_contours, canny, gray, source="color", **contour_kwargs
    )

    raw_lines, detector_name = detect_line_segments(canny)
    filtered_lines = filter_line_segments(
        raw_lines,
        gray.shape,
        min_length_ratio=config.min_line_length_ratio,
        max_lines=config.max_lines,
    )
    merged_lines = merge_collinear_lines(
        filtered_lines,
        gray.shape,
        angle_tolerance=config.collinear_angle_tolerance,
        distance_tolerance=config.collinear_distance_tolerance,
    )
    clusters = cluster_line_directions(
        merged_lines,
        tolerance=config.angle_cluster_tolerance,
        max_groups=5,
    )
    vanishing_points = estimate_all_vanishing_points(
        clusters,
        gray.shape,
        ransac_iterations=config.ransac_iterations,
        inlier_angle_threshold=config.inlier_angle_threshold,
    )
    line_candidates = build_line_quads(
        clusters,
        canny,
        gray,
        min_area_ratio=config.min_area_ratio,
        max_area_ratio=config.max_area_ratio,
        min_angle=config.fusion_min_corner_angle,
        max_angle=config.fusion_max_corner_angle,
        min_edge_support=config.min_edge_support,
        aspect_ratio_min=config.fusion_aspect_ratio_min,
        aspect_ratio_max=config.fusion_aspect_ratio_max,
    )
    expanded_color_candidates = _expand_color_seeds(
        color_candidates, merged_lines, canny, gray, contour_kwargs
    )
    contour_candidates = (
        canny_candidates
        + binary_candidates
        + strong_candidates
        + color_candidates
        + expanded_color_candidates
    )
    fused = fuse_candidates(contour_candidates, line_candidates)
    scored = score_candidates(
        fused,
        merged_lines,
        clusters,
        vanishing_points,
        max_area_ratio=config.max_area_ratio,
        angle_cluster_tolerance=config.angle_cluster_tolerance,
    )
    accepted, all_candidates = deduplicate_candidates(
        scored,
        gray.shape,
        acceptance_threshold=config.acceptance_threshold,
        polygon_iou_threshold=config.polygon_iou_threshold,
        center_distance_ratio=config.center_distance_ratio,
        max_detections=config.max_targets,
    )
    highest_score = max(
        (candidate["final_score"] for candidate in all_candidates), default=0.0
    )
    debug: dict[str, Any] = {
        "stats": {
            "contour_candidate_count": len(contour_candidates),
            "line_candidate_count": len(line_candidates),
            "fusion_candidate_count": len(fused),
            "accepted_count": len(accepted),
            "raw_line_count": len(raw_lines),
            "filtered_line_count": len(merged_lines),
            "direction_group_count": len(clusters),
            "highest_score": highest_score,
            "acceptance_threshold": config.acceptance_threshold,
            "line_detector": detector_name,
        },
        "candidates": _candidate_debug_rows(
            all_candidates[: config.debug_candidate_count]
        ),
        "images": {},
    }
    if config.algorithm_mode == "debug" or config.show_intermediate_images:
        cluster_lines = [
            line for cluster in clusters for line in cluster["lines"]
        ]
        images = {
            "原图": processing.copy(),
            "灰度图": cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR),
            "Canny": cv2.cvtColor(canny, cv2.COLOR_GRAY2BGR),
            "二值化": cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR),
            "强平滑边缘": cv2.cvtColor(strong_edges, cv2.COLOR_GRAY2BGR),
            "颜色前景": cv2.cvtColor(color_mask, cv2.COLOR_GRAY2BGR),
            "原始线段": _draw_lines(processing, raw_lines),
            "过滤后线段": _draw_lines(processing, merged_lines),
            "方向聚类": _draw_lines(processing, cluster_lines, use_clusters=True),
            "消失点": _draw_vanishing_points(
                _draw_lines(processing, cluster_lines, use_clusters=True),
                vanishing_points,
            ),
            "轮廓候选": _draw_candidates(processing, contour_candidates),
            "直线四边形": _draw_candidates(processing, line_candidates),
            "融合候选": _draw_candidates(processing, fused),
            "去重结果": _draw_candidates(processing, all_candidates),
        }
        debug["images"] = images
    if config.show_support_lines:
        debug["filtered_lines"] = merged_lines
    if config.show_vanishing_points:
        debug["vanishing_points"] = vanishing_points
    if config.show_candidate_quads:
        debug["_all_candidates"] = all_candidates
    return accepted, debug, scale
