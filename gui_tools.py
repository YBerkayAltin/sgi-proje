"""Physical monitor selection and the Windows emergency shortcut."""
import ctypes
import sys
from ctypes import wintypes
from math import ceil, floor
import numpy as np
from PySide6.QtCore import QAbstractNativeEventFilter, QRect, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import QApplication, QRubberBand, QWidget

from share_window import SafePreview

PANIC_KEYS = "Ctrl+Shift+F12"
PANIC_KEY_CHOICES = {PANIC_KEYS: 0x7B, "Ctrl+Shift+F11": 0x7A}


def physical_box(selection: QRect, canvas: QRect, size: tuple[int, int]):
    box = selection.intersected(canvas)
    if box.isEmpty() or min(size) <= 0:
        return None
    width, height = size
    x = box.left() - canvas.left()
    y = box.top() - canvas.top()
    left = floor(x * width / canvas.width())
    top = floor(y * height / canvas.height())
    right = ceil((x + box.width()) * width / canvas.width())
    bottom = ceil((y + box.height()) * height / canvas.height())
    return left, top, right - left, bottom - top


def qt_screen(monitor):
    def key(name):
        return str(name).casefold().replace("\\\\.\\", "")
    name = key(monitor.get("name", ""))
    screens = QApplication.screens()
    for screen in screens:
        if name and key(screen.name()) == name:
            return screen
    candidates = []
    for screen in screens:
        area, scale = screen.geometry(), screen.devicePixelRatio()
        if (area.x(), area.y()) == (monitor["left"], monitor["top"]) and (
                round(area.width()*scale), round(area.height()*scale)) == (monitor["width"], monitor["height"]):
            candidates.append(screen)
    return candidates[0] if len(candidates) == 1 else None


class DragSelection:
    def __init__(self, widget, canvas, finished):
        self.band = QRubberBand(QRubberBand.Shape.Rectangle, widget)
        self.canvas = canvas
        self.finished = finished
        self.origin = None

    def cancel(self):
        self.origin = None
        self.band.hide()

    def press(self, point):
        if self.canvas().contains(point):
            self.origin = point
            self.band.setGeometry(QRect(point, point))
            self.band.show()

    def move(self, point):
        if self.origin is not None:
            self.band.setGeometry(QRect(self.origin, point).normalized().intersected(self.canvas()))

    def release(self, point):
        if self.origin is not None:
            box = QRect(self.origin, point).normalized()
            self.cancel()
            if min(box.width(), box.height()) >= 4:
                self.finished(box)


class MaskPreview(SafePreview):
    selected = Signal(object)
    inspected = Signal(object)

    def __init__(self):
        super().__init__(repeat=True)
        self.armed = False
        self._details = ()
        self._unmasked_preview = False
        self._last_unmasked_at = float("-inf")
        self._debug_enabled = False
        self._debug_boxes = False
        self._debug_hud = False
        self._debug_hud_lines: tuple[str, ...] = ()
        self.drag = DragSelection(self, self.image_rect, self.selected.emit)

    def set_debug_overlay(self, enabled: bool, *, show_boxes: bool = False,
                          show_hud: bool = False, hud_lines: tuple[str, ...] = ()) -> None:
        new_enabled = bool(enabled)
        new_boxes = bool(new_enabled and show_boxes)
        new_hud = bool(new_enabled and show_hud)
        new_lines = tuple(hud_lines) if new_hud else ()
        if (new_enabled == self._debug_enabled and new_boxes == self._debug_boxes
                and new_hud == self._debug_hud and new_lines == self._debug_hud_lines):
            return
        self._debug_enabled = new_enabled
        self._debug_boxes = new_boxes
        self._debug_hud = new_hud
        self._debug_hud_lines = new_lines
        self.update()

    def present(self, output):
        if self._unmasked_preview:
            self._unmasked_preview = False
            self._last_unmasked_at = float("-inf")
            self._last_published_at = float("-inf")
        super().present(output)
        if self._image.isNull():
            self._details = ()
        elif output is not None and output.published_at == self._last_published_at:
            self._details = output.masks

    def present_unmasked(self, pixels, captured_at=None):
        """Show a raw pre-start preview strictly in the local control panel (never ShareWindow)."""
        if (pixels is None or not isinstance(pixels, np.ndarray) or pixels.dtype != np.uint8
                or pixels.ndim != 3 or pixels.shape[2] != 3 or pixels.size == 0):
            self.present(None)
            return
        if captured_at is not None and self._unmasked_preview and captured_at == self._last_unmasked_at:
            return
        contiguous = np.ascontiguousarray(pixels)
        height, width = contiguous.shape[:2]
        self._buffer = contiguous
        self._image = QImage(contiguous.data, width, height, contiguous.strides[0], QImage.Format.Format_BGR888)
        self._details = ()
        self._unmasked_preview = True
        self._last_unmasked_at = captured_at if captured_at is not None else float("-inf")
        self.painted_at = None
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self._unmasked_preview and not self._debug_enabled:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if self._unmasked_preview:
            painter.setPen(QPen(QColor("#d9445c"), 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(self.rect().adjusted(1, 1, -2, -2), 6, 6)
        if self._debug_enabled:
            font = QFont("Consolas", 9)
            painter.setFont(font)
            if self._debug_boxes and not self._image.isNull() and self._details:
                canvas = self.image_rect()
                img_w, img_h = self._image.width(), self._image.height()
                if canvas.width() > 0 and canvas.height() > 0 and img_w > 0 and img_h > 0:
                    sx = canvas.width() / img_w
                    sy = canvas.height() / img_h
                    colors = {
                        "ocr": QColor("#38bdf8"),
                        "yolo": QColor("#f472b6"),
                        "visual": QColor("#f472b6"),
                        "manual": QColor("#4ade80"),
                        "proactive": QColor("#fb923c"),
                        "guard": QColor("#facc15"),
                    }
                    for detail in self._details:
                        bx, by, bw, bh = detail.bounds
                        rx = canvas.left() + int(round(bx * sx))
                        ry = canvas.top() + int(round(by * sy))
                        rw = max(2, int(round(bw * sx)))
                        rh = max(2, int(round(bh * sy)))
                        origin_key = str(detail.origin or "").lower()
                        color = QColor("#a78bfa")
                        for key, col in colors.items():
                            if key in origin_key:
                                color = col
                                break
                        painter.setPen(QPen(color, 1.5))
                        painter.setBrush(Qt.BrushStyle.NoBrush)
                        painter.drawRect(rx, ry, rw, rh)
                        cat = getattr(detail.category, "value", detail.category) or detail.origin
                        tag = f"{cat} ({detail.origin})" if detail.origin else str(cat)
                        fm = painter.fontMetrics()
                        tw = fm.horizontalAdvance(tag) + 6
                        th = fm.height() + 2
                        ty = max(canvas.top(), ry - th)
                        painter.fillRect(rx, ty, tw, th, QColor(15, 13, 24, 210))
                        painter.setPen(color)
                        painter.drawText(rx + 3, ty + fm.ascent() + 1, tag)
            if self._debug_hud and self._debug_hud_lines:
                fm = painter.fontMetrics()
                pad = 6
                line_h = fm.height() + 2
                box_w = max(fm.horizontalAdvance(line) for line in self._debug_hud_lines) + pad * 2
                box_h = line_h * len(self._debug_hud_lines) + pad * 2 - 2
                x0 = max(8, self.width() - box_w - 10)
                y0 = 10
                painter.setPen(QPen(QColor(167, 139, 250, 180), 1))
                painter.setBrush(QColor(15, 13, 24, 215))
                painter.drawRoundedRect(x0, y0, box_w, box_h, 5, 5)
                painter.setPen(QColor("#e9d5ff"))
                for idx, line in enumerate(self._debug_hud_lines):
                    painter.drawText(x0 + pad, y0 + pad + fm.ascent() + idx * line_h, line)
        painter.end()

    def arm(self, enabled):
        self.armed = enabled
        self.drag.cancel()
        self.setCursor(Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor)

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self._unmasked_preview:
            return
        position = event.position().toPoint()
        if self.armed:
            self.drag.press(position)
            return
        point = physical_box(QRect(position.x(), position.y(), 1, 1), self.image_rect(),
                             (self._image.width(), self._image.height()))
        matches = ()
        if point is not None:
            px, py, pw, ph = point
            matches = tuple(detail for detail in self._details for x, y, w, h in (detail.bounds,)
                            if x < px + pw and px < x + w and y < py + ph and py < y + h)
        self.inspected.emit(matches)

    def mouseMoveEvent(self, event):
        self.drag.move(event.position().toPoint())

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.drag.release(event.position().toPoint())


class RegionPicker(QWidget):
    selected = Signal(object)

    def __init__(self, screen, size):
        super().__init__(None, Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint
                         | Qt.WindowType.WindowStaysOnTopHint)
        self.setStyleSheet("background-color: #253558;")
        self.setWindowOpacity(0.48)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setGeometry(screen.geometry())
        self.drag = DragSelection(self, self.rect, lambda box: self._finish(physical_box(box, self.rect(), size)))

    def _finish(self, box):
        self.close()
        self.selected.emit(box)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.close()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.drag.press(event.position().toPoint())

    def mouseMoveEvent(self, event):
        self.drag.move(event.position().toPoint())

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.drag.release(event.position().toPoint())


class PanicShortcut(QAbstractNativeEventFilter):
    HOTKEY_ID = 0x5F14
    WM_HOTKEY = 0x0312

    def __init__(self, window, callback, keys=PANIC_KEYS):
        super().__init__()
        self.hwnd = None
        self.callback = callback
        self.local = None
        if sys.platform == "win32":
            hwnd = wintypes.HWND(int(window.winId()))
            # MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT
            if ctypes.windll.user32.RegisterHotKey(hwnd, self.HOTKEY_ID, 0x4006, PANIC_KEY_CHOICES[keys]):
                self.hwnd = hwnd
                QApplication.instance().installNativeEventFilter(self)
        if self.hwnd is None:
            self.local = QShortcut(QKeySequence(keys), window)
            self.local.setContext(Qt.ShortcutContext.ApplicationShortcut)
            self.local.activated.connect(callback)

    def nativeEventFilter(self, event_type, message):
        if self.hwnd is not None and bytes(event_type) in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
            event = wintypes.MSG.from_address(int(message))
            if event.message == self.WM_HOTKEY and event.wParam == self.HOTKEY_ID and event.hWnd == self.hwnd.value:
                self.callback()
                return True, 0
        return False, 0

    def close(self):
        if self.hwnd is not None:
            QApplication.instance().removeNativeEventFilter(self)
            ctypes.windll.user32.UnregisterHotKey(self.hwnd, self.HOTKEY_ID)
            self.hwnd = None
        if self.local is not None:
            self.local.setEnabled(False)
            self.local.deleteLater()
            self.local = None
