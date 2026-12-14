"""Physical monitor selection and the Windows emergency shortcut."""
import ctypes
import sys
from ctypes import wintypes
from math import ceil, floor
from PySide6.QtCore import QAbstractNativeEventFilter, QRect, Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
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
        self.drag = DragSelection(self, self.image_rect, self.selected.emit)

    def present(self, output):
        super().present(output)
        if self._image.isNull():
            self._details = ()
        elif output is not None and output.published_at == self._last_published_at:
            self._details = output.masks

    def arm(self, enabled):
        self.armed = enabled
        self.drag.cancel()
        self.setCursor(Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor)

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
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
