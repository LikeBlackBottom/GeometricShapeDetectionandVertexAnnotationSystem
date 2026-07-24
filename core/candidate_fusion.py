"""Contour/line candidate fusion and interpretable weighted scoring."""

from __future__ import annotations

from typing import Any

import numpy as np

from core.quad_builder import (
    line_structure_score,
    vanishing_consistency_score,
)
from utils.geometry import quadrilateral_iou


Candidate = dict[str, Any]


def fuse_candidates(
    contour_candidates: list[Candidate],
    line_candidates: list[Candidate],
    overlap_threshold: float = 0.30,
) -> list[Candidate]:
    """Fuse overlapping discoveries while retaining the best-supported quad."""
    fused: list[Candidate] = []
    all_candidates = sorted(
        contour_candidates + line_candidates,
        key=lambda item: item["preliminary_score"],
        reverse=True,
    )
    for candidate in all_candidates:
        match = next(
            (
                existing
                for existing in fused
                if quadrilateral_iou(candidate["quad"], existing["quad"])
                >= overlap_threshold
            ),
            None,
        )
        if match is None:
            copied = dict(candidate)
            copied["features"] = dict(candidate["features"])
            copied["sources"] = list(candidate["sources"])
            fused.append(copied)
            continue
        match["sources"] = sorted(set(match["sources"] + candidate["sources"]))
        match["source_count"] = len(match["sources"])
        existing_support = match["features"]["edge_support"]["mean_support"]
        candidate_support = candidate["features"]["edge_support"]["mean_support"]
        if (
            candidate_support + candidate["preliminary_score"] * 0.2
            > existing_support + match["preliminary_score"] * 0.2
        ):
            preserved_sources = match["sources"]
            preserved_count = match["source_count"]
            replacement = dict(candidate)
            replacement["features"] = dict(candidate["features"])
            match.clear()
            match.update(replacement)
            match["sources"] = preserved_sources
            match["source_count"] = preserved_count
        match["source"] = "+".join(match["sources"])
        match["preliminary_score"] = max(
            match["preliminary_score"], candidate["preliminary_score"]
        )
    return fused


def _area_score(area_ratio: float, max_area_ratio: float) -> float:
    if area_ratio <= 0:
        return 0.0
    rising = min(1.0, area_ratio / 0.07)
    if area_ratio <= max_area_ratio * 0.78:
        return rising
    fall = max(0.0, (max_area_ratio - area_ratio) / max(max_area_ratio * 0.22, 1e-6))
    return min(rising, fall)


def score_candidates(
    candidates: list[Candidate],
    lines: list[dict[str, Any]],
    clusters: list[dict[str, Any]],
    vanishing_points: list[dict[str, Any]],
    *,
    max_area_ratio: float,
    angle_cluster_tolerance: float,
) -> list[Candidate]:
    """Calculate all requested feature terms and the final weighted score."""
    for candidate in candidates:
        features = candidate["features"]
        features["line_structure"] = max(
            float(features.get("line_structure", 0.0)),
            line_structure_score(
                candidate["quad"], lines, angle_tolerance=angle_cluster_tolerance
            ),
        )
        features["vanishing_score"] = vanishing_consistency_score(
            candidate["quad"], clusters, vanishing_points
        )
        area_score = _area_score(float(candidate["area_ratio"]), max_area_ratio)
        solidity_score = float(
            np.clip((candidate["solidity"] - 0.40) / 0.60, 0.0, 1.0)
        )
        rectangularity_score = float(
            np.clip((candidate["rectangularity"] - 0.25) / 0.75, 0.0, 1.0)
        )
        edge_support_score = float(features["edge_support"]["mean_support"])
        line_score = float(features["line_structure"])
        vanishing_score = float(features["vanishing_score"])
        angle_score = float(features["angle_score"])
        aspect = max(float(candidate["aspect_ratio"]), 1e-6)
        aspect_score = float(
            np.clip(1.0 - abs(np.log(aspect / 1.8)) / np.log(5.0), 0.0, 1.0)
        )
        contrast_score = float(features["foreground_contrast"])
        source_count_score = min(1.0, candidate["source_count"] / 3.0)
        features.update(
            {
                "area_score": area_score,
                "solidity_score": solidity_score,
                "rectangularity_score": rectangularity_score,
                "edge_support_score": edge_support_score,
                "aspect_ratio_score": aspect_score,
                "source_count_score": source_count_score,
            }
        )
        candidate["final_score"] = float(
            0.16 * area_score
            + 0.10 * solidity_score
            + 0.10 * rectangularity_score
            + 0.18 * edge_support_score
            + 0.15 * line_score
            + 0.14 * vanishing_score
            + 0.07 * angle_score
            + 0.04 * aspect_score
            + 0.03 * contrast_score
            + 0.03 * source_count_score
        )
        # Very large low-contrast line assemblies are commonly table/cabinet
        # boundaries or a union spanning multiple objects. Penalize them as a
        # whole instead of rejecting on one hard feature.
        if candidate["area_ratio"] > 0.25 and contrast_score < 0.22:
            candidate["final_score"] *= float(
                0.58 + 0.22 * (contrast_score / 0.22)
            )
    candidates.sort(key=lambda item: item["final_score"], reverse=True)
    return candidates
