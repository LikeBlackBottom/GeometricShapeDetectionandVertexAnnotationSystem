"""Unicode-safe image input and output helpers for OpenCV on Windows."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


SUPPORTED_INPUT_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SUPPORTED_OUTPUT_SUFFIXES = {".jpg", ".jpeg", ".png"}


class ImageIOError(RuntimeError):
    """Raised when an image cannot be decoded or encoded."""


def read_image(path: str | Path) -> np.ndarray:
    """Read an image from an English or Unicode path."""
    image_path = Path(path)
    if not image_path.is_file():
        raise ImageIOError(f"图片不存在：{image_path}")
    if image_path.suffix.lower() not in SUPPORTED_INPUT_SUFFIXES:
        raise ImageIOError(f"不支持的图片格式：{image_path.suffix or '无扩展名'}")
    try:
        data = np.fromfile(str(image_path), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    except (OSError, ValueError, cv2.error) as exc:
        raise ImageIOError(f"读取图片失败：{exc}") from exc
    if image is None or image.size == 0:
        raise ImageIOError("图片已损坏或无法解码。")
    return image


def write_image(path: str | Path, image: np.ndarray, jpeg_quality: int = 95) -> None:
    """Write an image to an English or Unicode path."""
    if image is None or image.size == 0:
        raise ImageIOError("没有可保存的结果图片。")
    output_path = Path(path)
    suffix = output_path.suffix.lower()
    if suffix not in SUPPORTED_OUTPUT_SUFFIXES:
        raise ImageIOError(f"不支持的保存格式：{suffix or '无扩展名'}")
    params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality] if suffix in {".jpg", ".jpeg"} else []
    try:
        ok, encoded = cv2.imencode(suffix, image, params)
        if not ok:
            raise ImageIOError("OpenCV 无法编码结果图片。")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        encoded.tofile(str(output_path))
    except (OSError, cv2.error) as exc:
        raise ImageIOError(f"保存图片失败：{exc}") from exc
