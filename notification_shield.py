"""Proactive Windows toast and desktop notification popup detector (Notification Shield)."""
import ctypes
from ctypes import wintypes
import logging
import sys

from change_detection import Rectangle
from sensitive import clip

_log = logging.getLogger(__name__)

_GWL_EXSTYLE = -20
_WS_EX_TOPMOST = 0x00000008
_WS_EX_TOOLWINDOW = 0x00000080
_WS_EX_NOACTIVATE = 0x08000000
_DWMWA_EXTENDED_FRAME_BOUNDS = 9
_DWMWA_CLOAKED = 14

_TOAST_TITLES = frozenset({
    "new notification",
    "yeni bildirim",
    "notification",
    "bildirim",
})
_WIN11_TOAST_WINDOW_TITLES = ("Yeni bildirim", "New notification")
_TOAST_CLASS_PREFIXES = (
    "Windows.UI.Core.CoreWindow",
    "ToastView",
    "Chrome_WidgetWin_1",
)
_NOTIFICATION_KEYWORDS = (
    "notification",
    "bildirim",
    "toast",
    "whatsapp",
    "slack",
    "telegram",
    "discord",
    "microsoft teams",
    "outlook",
)


def is_notification_window(
    *,
    class_name: str,
    title: str,
    screen_rect: tuple[int, int, int, int],
    ex_style: int,
    monitor_rect: tuple[int, int, int, int],
) -> bool:
    """Identify transient desktop toast/notification popups without OCR."""
    left, top, right, bottom = screen_rect
    width, height = right - left, bottom - top
    if width < 120 or height < 40 or width > 620 or height > 420:
        return False

    ml, mt, mr, mb = monitor_rect
    mw, mh = mr - ml, mb - mt
    if mw <= 0 or mh <= 0:
        return False

    lower_title = title.strip().casefold()
    # Native Windows 10/11 Action Center / Toast host window.
    if class_name == "Windows.UI.Core.CoreWindow" and lower_title in _TOAST_TITLES:
        return True

    # Transient topmost non-activating / tool popup in a notification corner (right edge).
    is_topmost = bool(ex_style & _WS_EX_TOPMOST)
    is_transient = bool(ex_style & (_WS_EX_NOACTIVATE | _WS_EX_TOOLWINDOW))
    near_right_edge = right >= mr - max(80, int(mw * 0.12))
    near_vertical_edge = bottom >= mb - max(180, int(mh * 0.35)) or top <= mt + max(120, int(mh * 0.2))
    if not (is_topmost and near_right_edge and near_vertical_edge):
        return False

    if is_transient and any(class_name.startswith(prefix) for prefix in _TOAST_CLASS_PREFIXES):
        if not lower_title or any(keyword in lower_title for keyword in _NOTIFICATION_KEYWORDS):
            return True
    return False


def detect_notification_boxes(
    region: Rectangle,
    monitor_bounds: Rectangle,
    *,
    exclude_hwnds: frozenset[int] = frozenset(),
    padding: int = 6,
) -> tuple[Rectangle, ...]:
    """Enumerate visible Windows notification popups overlapping the capture region."""
    if sys.platform != "win32":
        return ()
    user = ctypes.windll.user32
    dwm = ctypes.windll.dwmapi
    mx, my, mw, mh = monitor_bounds
    monitor_rect = (mx, my, mx + mw, my + mh)
    rx, ry, rw, rh = region
    found: list[Rectangle] = []
    seen_hwnds: set[int] = set()

    def _is_cloaked(hwnd) -> bool:
        cloaked = ctypes.c_int(0)
        return (dwm.DwmGetWindowAttribute(hwnd, _DWMWA_CLOAKED, ctypes.byref(cloaked), ctypes.sizeof(cloaked)) == 0
                and cloaked.value != 0)

    def _window_rect(hwnd) -> tuple[int, int, int, int] | None:
        rect = wintypes.RECT()
        if dwm.DwmGetWindowAttribute(hwnd, _DWMWA_EXTENDED_FRAME_BOUNDS, ctypes.byref(rect), ctypes.sizeof(rect)) != 0:
            if not user.GetWindowRect(hwnd, ctypes.byref(rect)):
                return None
        return (rect.left, rect.top, rect.right, rect.bottom)

    # 1. Windows 10/11 native toast host lives in ZBID_IMMERSIVE_NOTIFICATION, which EnumWindows skips.
    for toast_title in _WIN11_TOAST_WINDOW_TITLES:
        hwnd = user.FindWindowW("Windows.UI.Core.CoreWindow", toast_title)
        if not hwnd:
            continue
        handle_int = int(hwnd)
        if handle_int in exclude_hwnds or handle_int in seen_hwnds:
            continue
        if not user.IsWindowVisible(hwnd) or user.IsIconic(hwnd) or _is_cloaked(hwnd):
            continue
        screen_rect = _window_rect(hwnd)
        if screen_rect is None:
            continue
        left, top, right, bottom = screen_rect
        width, height = right - left, bottom - top
        if width < 80 or height < 30 or width > 800 or height > 520:
            continue
        local = (left - rx, top - ry, width, height)
        clipped = clip(local, (rw, rh), padding)
        if clipped is not None:
            found.append(clipped)
            seen_hwnds.add(handle_int)

    # 2. Third-party transient desktop popups (WhatsApp/Slack/Teams/Electron/etc.) via EnumWindows.
    enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def callback(hwnd, _lparam):
        handle_int = int(hwnd)
        if handle_int in exclude_hwnds or handle_int in seen_hwnds:
            return True
        if not user.IsWindowVisible(hwnd) or user.IsIconic(hwnd) or _is_cloaked(hwnd):
            return True
        screen_rect = _window_rect(hwnd)
        if screen_rect is None:
            return True
        left, top, right, bottom = screen_rect
        ex_style = int(user.GetWindowLongW(hwnd, _GWL_EXSTYLE))

        class_buf = ctypes.create_unicode_buffer(256)
        user.GetClassNameW(hwnd, class_buf, 256)
        title_buf = ctypes.create_unicode_buffer(256)
        user.GetWindowTextW(hwnd, title_buf, 256)

        if is_notification_window(
            class_name=class_buf.value,
            title=title_buf.value,
            screen_rect=screen_rect,
            ex_style=ex_style,
            monitor_rect=monitor_rect,
        ):
            local = (left - rx, top - ry, right - left, bottom - top)
            clipped = clip(local, (rw, rh), padding)
            if clipped is not None:
                found.append(clipped)
                seen_hwnds.add(handle_int)
        return True

    try:
        user.EnumWindows(enum_proc(callback), 0)
    except Exception:
        _log.debug("Bildirim pencereleri taranamadı.", exc_info=True)
        return ()
    return tuple(found)
