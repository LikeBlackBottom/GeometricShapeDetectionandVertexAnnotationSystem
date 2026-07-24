"""Run the fusion detector over user-provided real sample photos."""

from __future__ import annotations

from pathlib import Path
import argparse
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.detector import DetectionConfig, ShapeDetector
from core.image_io import read_image, write_image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument(
        "--mode", choices=["fusion", "debug", "package"], default="fusion"
    )
    args = parser.parse_args()
    output_dir = PROJECT_ROOT / "output" / "real_samples"
    output_dir.mkdir(parents=True, exist_ok=True)
    files = sorted((PROJECT_ROOT / "samples").glob("*.jpg"))
    if args.limit > 0:
        files = files[: args.limit]
    print(f"REAL_SAMPLE_COUNT={len(files)}")
    for path in files:
        detector = ShapeDetector(
            DetectionConfig(
                algorithm_mode="debug" if args.debug else args.mode,
                show_intermediate_images=args.debug,
            )
        )
        result, shapes, debug = detector.detect_with_debug(read_image(path))
        write_image(output_dir / f"{path.stem}_fusion_result.jpg", result)
        if args.debug:
            for stage_name, stage_image in debug["images"].items():
                safe_name = stage_name.replace("/", "_")
                write_image(
                    output_dir / f"{path.stem}_debug_{safe_name}.jpg", stage_image
                )
        stats = debug.get("stats", {})
        scores = [
            (
                round(shape["score"], 3),
                round(shape.get("edge_support", 0.0), 2),
                round(shape.get("line_structure", 0.0), 2),
                round(shape.get("vanishing_score", 0.0), 2),
                shape["corner_source"],
            )
            for shape in shapes
        ]
        print(
            path.name,
            f"found={len(shapes)}",
            f"contour={stats.get('contour_candidate_count', 0)}",
            f"line_quad={stats.get('line_candidate_count', 0)}",
            f"fused={stats.get('fusion_candidate_count', 0)}",
            f"top={stats.get('highest_score', 0.0):.3f}",
            f"scores={scores}",
        )
        print(
            "  TOP_CANDIDATES",
            [
                (
                    row["candidate_id"],
                    row["source"],
                    round(row["area_ratio"], 3),
                    round(row["edge_support"], 2),
                    round(row["line_structure"], 2),
                    round(row["foreground_contrast"], 2),
                    round(row["final_score"], 3),
                    row["accepted"],
                    row["reject_reason"],
                )
                for row in debug.get("candidates", [])[:10]
            ],
        )


if __name__ == "__main__":
    main()
