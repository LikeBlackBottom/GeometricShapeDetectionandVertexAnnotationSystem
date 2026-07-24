"""Polygon-aware candidate non-maximum suppression."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from utils.geometry import quadrilateral_iou, quadrilateral_overlap_min


Candidate = dict[str, Any]


def _same_center_region(
    first: Candidate,
    second: Candidate,
    image_diagonal: float,
    center_distance_ratio: float,
) -> bool:
    first_center = np.asarray(first["center"], dtype=np.float64)
    second_center = np.asarray(second["center"], dtype=np.float64)
    distance = float(np.linalg.norm(first_center - second_center))
    area_ratio = max(first["area"], second["area"]) / max(
        min(first["area"], second["area"]), 1e-6
    )
    return distance <= image_diagonal * center_distance_ratio and area_ratio <= 1.8


def deduplicate_candidates(
    candidates: list[Candidate],
    image_shape: tuple[int, int],
    *,
    acceptance_threshold: float = 0.52,
    polygon_iou_threshold: float = 0.45,
    center_distance_ratio: float = 0.08,
    max_detections: int = 5,
) -> tuple[list[Candidate], list[Candidate]]:
    """Mark rejected candidates and retain only high-score unique quads."""
    height, width = image_shape
    diagonal = math.hypot(width, height)
    accepted: list[Candidate] = []
    def priority(item: Candidate) -> float:
        contour_bonus = (
            0.035
            if any(source.startswith("contour") for source in item["sources"])
            else 0.0
        )
        source_bonus = 0.075 * max(0, item["source_count"] - 1)
        return float(item["final_score"] + contour_bonus + source_bonus)

    ordered = sorted(candidates, key=priority, reverse=True)
    for candidate_id, candidate in enumerate(ordered, start=1):
        candidate["candidate_id"] = candidate_id
        candidate["accepted"] = False
        if candidate["final_score"] < acceptance_threshold:
            candidate["reject_reason"] = "评分低于阈值"
            continue
        duplicate = next(
            (
                existing
                for existing in accepted
                if (
                    quadrilateral_iou(candidate["quad"], existing["quad"])
                    > polygon_iou_threshold
                    or (
                        quadrilateral_overlap_min(
                            candidate["quad"], existing["quad"]
                        )
                        > 0.68
                        and max(candidate["area"], existing["area"])
                        / max(min(candidate["area"], existing["area"]), 1e-6)
                        <= 2.2
                    )
                )
                or _same_center_region(
                    candidate, existing, diagonal, center_distance_ratio
                )
            ),
            None,
        )
        if duplicate is not None:
            candidate["reject_reason"] = (
                f"与候选 {duplicate['candidate_id']} 重复"
            )
            continue
        if len(accepted) >= max_detections:
            candidate["reject_reason"] = "超过最大检测数量"
            continue
        candidate["accepted"] = True
        candidate["reject_reason"] = ""
        accepted.append(candidate)
    return accepted, ordered
