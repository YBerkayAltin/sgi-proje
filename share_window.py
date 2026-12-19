from time import perf_counter

import numpy as np
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QImage, QKeyEvent, QPaintEvent, QPainter
from PySide6.QtWidgets import QWidget

from safe_frame import SafeOutput

SHARE_TITLE = "SensitiveScreenGuard - Paylaşılabilir Görüntü"


class SafePreview(QWidget):
    def __init__(self, *, repeat: bool = False) -> None:
        super().__init__()
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self._repeat = repeat
        self._image = QImage()
        self._buffer: np.ndarray | None = None
        self._last_published_at = float("-inf")
        self.painted_at: float | None = None

    def present(self, output: SafeOutput | None) -> None:
        if output is not None and not isinstance(output, SafeOutput):
            raise TypeError("Paylaşım penceresi yalnızca onaylı kare çıktısını alır.")
        if output is None or output.frame_id is None:
            if not self._image.isNull():
                self._image = QImage()
                self._buffer = None
                self.painted_at = None
                self.repaint()
            return

        if output.published_at is None or output.captured_at is None:
            self.present(None)
            return
        if output.published_at < self._last_published_at or (
                output.published_at == self._last_published_at and not (self._repeat and self._image.isNull())):
            return
        pixels = output.image
        if (not isinstance(pixels, np.ndarray) or pixels.dtype != np.uint8 or pixels.ndim != 3
                or pixels.shape[2] != 3 or pixels.size == 0 or pixels.flags.writeable or not pixels.flags.c_contiguous):
            self.present(None)
            return
        height, width = pixels.shape[:2]
        # SafeOutput seals pixels read-only and contiguous; keep a reference instead of copying.
        self._buffer = pixels
        self._image = QImage(pixels.data, width, height, pixels.strides[0], QImage.Format.Format_BGR888)
        self._last_published_at = output.published_at
        self.painted_at = None
        self.update()

    def image_rect(self) -> QRect:
        size = self._image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        return QRect((self.width() - size.width()) // 2, (self.height() - size.height()) // 2,
                     size.width(), size.height())

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.GlobalColor.black)
        if not self._image.isNull():
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
            painter.drawImage(self.image_rect(), self._image)
        painter.end()
        if not self._image.isNull() and self.painted_at is None and self.isVisible():
            self.painted_at = perf_counter()


class ShareWindow(SafePreview):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(SHARE_TITLE)
        self.setMinimumSize(240, 135)
        self.resize(900, 506)
        self._showing_interim = False

    def present_stream(self, approved: SafeOutput | None, interim: SafeOutput | None) -> None:
        if self._showing_interim and interim is None:
            # On pause or invalidation the approved reference can predate the interim display.
            self._last_published_at = float("-inf")
        self._showing_interim = interim is not None
        self.present(interim or approved)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_F11 or (event.key() == Qt.Key.Key_Escape and self.isFullScreen()):
            self.showNormal() if self.isFullScreen() else self.showFullScreen()
        else:
            super().keyPressEvent(event)
