"""Tests for Unicode-safe image reading and writing."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from core.image_io import ImageIOError, read_image, write_image


class ImageIOTests(unittest.TestCase):
    def setUp(self) -> None:
        self.image = np.full((80, 120, 3), (20, 130, 220), dtype=np.uint8)

    def test_png_english_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.png"
            write_image(path, self.image)
            loaded = read_image(path)
            np.testing.assert_array_equal(loaded, self.image)

    def test_png_chinese_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "中文目录" / "几何图形.png"
            write_image(path, self.image)
            loaded = read_image(path)
            np.testing.assert_array_equal(loaded, self.image)

    def test_jpg(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "photo.jpg"
            write_image(path, self.image)
            loaded = read_image(path)
            self.assertEqual(loaded.shape, self.image.shape)

    def test_missing_file(self) -> None:
        with self.assertRaises(ImageIOError):
            read_image(Path("definitely_missing_image.png"))


if __name__ == "__main__":
    unittest.main()
