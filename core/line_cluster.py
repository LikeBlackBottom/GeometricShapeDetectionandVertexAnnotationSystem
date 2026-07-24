"""Dependency-free clustering of undirected line orientations."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from core.line_detector import Line, angle_difference


DirectionCluster = dict[str, Any]


def _axial_mean(lines: list[Line]) -> float:
    weights = np.asarray(
        [max(1.0, line["length"] * line.get("weight", 1.0)) for line in lines],
        dtype=np.float64,
    )
    radians = np.deg2rad([line["angle"] * 2.0 for line in lines])
    sine = float(np.sum(np.sin(radians) * weights))
    cosine = float(np.sum(np.cos(radians) * weights))
    return (math.degrees(math.atan2(sine, cosine)) / 2.0) % 180.0


def cluster_line_directions(
    lines: list[Line],
    tolerance: float = 12.0,
    max_groups: int = 5,
) -> list[DirectionCluster]:
    """Greedily cluster line angles using circular 180-degree distance."""
    clusters: list[list[Line]] = []
    for line in sorted(lines, key=lambda item: item["length"], reverse=True):
        if not clusters:
            clusters.append([line])
            continue
        means = [_axial_mean(cluster) for cluster in clusters]
        distances = [angle_difference(line["angle"], mean) for mean in means]
        best = int(np.argmin(distances))
        if distances[best] <= tolerance:
            clusters[best].append(line)
        else:
            clusters.append([line])

    output: list[DirectionCluster] = []
    total_length_all = sum(line["length"] for line in lines) or 1.0
    for group_id, group_lines in enumerate(clusters):
        total_length = float(
            sum(line["length"] * line.get("weight", 1.0) for line in group_lines)
        )
        mean_angle = _axial_mean(group_lines)
        compactness = float(
            np.mean(
                [
                    max(0.0, 1.0 - angle_difference(line["angle"], mean_angle) / tolerance)
                    for line in group_lines
                ]
            )
        )
        output.append(
            {
                "group_id": group_id,
                "mean_angle": mean_angle,
                "total_length": total_length,
                "line_count": len(group_lines),
                "confidence": float(
                    min(1.0, total_length / total_length_all * 2.0) * compactness
                ),
                "lines": group_lines,
            }
        )
    output.sort(key=lambda item: item["total_length"], reverse=True)
    output = output[:max_groups]
    for group_id, cluster in enumerate(output):
        cluster["group_id"] = group_id
        for line in cluster["lines"]:
            line["group_id"] = group_id
    return output
