"""Reusable GUI widgets."""

from __future__ import annotations

import cv2
import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import QLabel


def bgr_to_pixmap(image: np.ndarray) -> QPixmap:
    """Convert an OpenCV BGR image into a detached Qt pixmap."""
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height, width, channels = rgb.shape
    qimage = QImage(rgb.data, width, height, channels * width, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(qimage)


class ImagePreview(QLabel):
    """Aspect-ratio-preserving image preview with an empty-state message."""

    def __init__(self, placeholder: str) -> None:
        super().__init__(placeholder)
        self._source: QPixmap | None = None
        self._placeholder = placeholder
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(380, 300)
        self.setObjectName("imagePreview")

    def set_image(self, image: np.ndarray) -> None:
        self._source = bgr_to_pixmap(image)
        self._refresh()

    def clear_image(self) -> None:
        self._source = None
        self.clear()
        self.setText(self._placeholder)

    def resizeEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        super().resizeEvent(event)
        self._refresh()

    def _refresh(self) -> None:
        if self._source is None:
            return
        target = self.size()
        self.setPixmap(
            self._source.scaled(target, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        )
