"""Generate deterministic offline sample images for demos and tests."""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.image_io import write_image


OUTPUT_DIR = PROJECT_ROOT / "samples" / "generated"
SIZE = (760, 1200, 3)


def regular_polygon(
    center: tuple[int, int], radius: int, sides: int, rotation_degrees: float = -90
) -> np.ndarray:
    """Create integer vertices for a regular polygon."""
    angles = np.linspace(0, 2 * np.pi, sides, endpoint=False) + np.deg2rad(rotation_degrees)
    points = np.column_stack(
        (center[0] + radius * np.cos(angles), center[1] + radius * np.sin(angles))
    )
    return np.rint(points).astype(np.int32)


def _base(color: tuple[int, int, int] = (245, 245, 245)) -> np.ndarray:
    image = np.empty(SIZE, dtype=np.uint8)
    image[:] = color
    return image


def _draw_standard_shapes(image: np.ndarray) -> None:
    colors = [(45, 75, 220), (60, 180, 75), (210, 120, 45), (180, 75, 180)]
    cv2.fillPoly(image, [np.array([[90, 250], [230, 70], [370, 250]], np.int32)], colors[0])
    cv2.rectangle(image, (440, 70), (700, 250), colors[1], -1)
    cv2.rectangle(image, (780, 70), (960, 250), colors[2], -1)
    cv2.fillPoly(image, [regular_polygon((160, 510), 125, 5)], colors[3])
    cv2.fillPoly(image, [regular_polygon((490, 510), 125, 6)], (45, 170, 200))
    cv2.circle(image, (850, 510), 125, (170, 90, 50), -1)


def generate_all() -> list[Path]:
    """Create all required sample scenes and return their paths."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    generated: list[tuple[str, np.ndarray]] = []

    standard = _base()
    _draw_standard_shapes(standard)
    generated.append(("01_all_shapes.png", standard))

    rotated = _base((232, 238, 242))
    box = cv2.boxPoints(((600, 380), (430, 230), 27)).astype(np.int32)
    cv2.fillPoly(rotated, [box], (50, 135, 220))
    generated.append(("02_rotated_rectangle.png", rotated))

    dark = _base((22, 28, 38))
    cv2.fillPoly(dark, [regular_polygon((310, 380), 180, 3)], (220, 230, 245))
    cv2.fillPoly(dark, [regular_polygon((790, 380), 175, 6)], (120, 220, 240))
    generated.append(("03_dark_background.png", dark))

    noisy = standard.astype(np.int16)
    rng = np.random.default_rng(20260724)
    noisy += rng.normal(0, 11, noisy.shape).astype(np.int16)
    generated.append(("04_gaussian_noise.png", np.clip(noisy, 0, 255).astype(np.uint8)))

    multiple = _base()
    for row in range(2):
        for column in range(4):
            center = (150 + column * 285, 210 + row * 340)
            sides = 3 + (row * 4 + column) % 4
            cv2.fillPoly(
                multiple,
                [regular_polygon(center, 95, sides)],
                (50 + column * 35, 80 + row * 90, 210 - column * 25),
            )
    generated.append(("05_multiple_shapes.png", multiple))

    boundary = _base()
    cv2.rectangle(boundary, (0, 180), (290, 520), (60, 160, 220), -1)
    cv2.circle(boundary, (790, 360), 170, (80, 190, 90), -1)
    generated.append(("06_near_boundary.png", boundary))

    blank = _base()
    generated.append(("07_blank.png", blank))

    # Packaging-specific stress scene: textured wood background plus dense
    # print and decoration inside two independent outer boxes.
    wood = _base((125, 174, 205))
    rng = np.random.default_rng(20260725)
    noise = rng.normal(0, 7, wood.shape).astype(np.int16)
    wood = np.clip(wood.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    for y in range(20, SIZE[0], 24):
        cv2.line(wood, (0, y), (SIZE[1] - 1, y + rng.integers(-5, 6)), (90, 135, 170), 2)
    for x in range(40, SIZE[1], 170):
        cv2.ellipse(wood, (x, 350), (80, 300), 0, 80, 280, (105, 150, 185), 2)

    red_box = np.array([[105, 155], [505, 120], [535, 610], [135, 635]], np.int32)
    cv2.fillConvexPoly(wood, red_box, (35, 45, 205))
    cv2.polylines(wood, [red_box], True, (20, 25, 75), 7, cv2.LINE_AA)
    cv2.putText(wood, "HEALTH", (195, 280), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (245, 245, 245), 4)
    cv2.putText(wood, "PRODUCT", (175, 345), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (245, 245, 245), 3)
    for y in range(405, 555, 28):
        cv2.line(wood, (190, y), (455, y - 8), (235, 220, 220), 3)

    white_box = np.array([[655, 135], [1090, 175], [1050, 625], [625, 585]], np.int32)
    cv2.fillConvexPoly(wood, white_box, (244, 244, 238))
    cv2.polylines(wood, [white_box], True, (70, 75, 80), 7, cv2.LINE_AA)
    cv2.rectangle(wood, (720, 235), (985, 335), (210, 105, 30), -1)
    cv2.circle(wood, (850, 435), 85, (25, 210, 235), -1)
    cv2.circle(wood, (850, 435), 42, (210, 105, 30), -1)
    cv2.putText(wood, "MEDICINE", (700, 535), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (55, 60, 65), 3)
    generated.append(("08_packages_on_wood.png", wood))

    paths: list[Path] = []
    for filename, image in generated:
        path = OUTPUT_DIR / filename
        write_image(path, image)
        paths.append(path)
    return paths


if __name__ == "__main__":
    for generated_path in generate_all():
        print(generated_path)
