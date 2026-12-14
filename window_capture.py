"""Select and capture a top-level Windows window by its native handle."""

import ctypes
import os
import sys
from ctypes import wintypes
from dataclasses import dataclass
from threading import Event, Lock
from time import perf_counter

import cv2


@dataclass(frozen=True, eq=False)
class WindowTarget:
    hwnd: int
    pid: int
    thread: int


def _owner(user, handle):
    pid = wintypes.DWORD()
    thread = user.GetWindowThreadProcessId(handle, ctypes.byref(pid))
    return pid.value, thread


def _visible(user, handle):
    cloaked = wintypes.DWORD()
    ctypes.windll.dwmapi.DwmGetWindowAttribute(handle, 14, ctypes.byref(cloaked), ctypes.sizeof(cloaked))
    return bool(user.IsWindowVisible(handle) and not cloaked.value)


def window_state(target: WindowTarget) -> str | None:
    if sys.platform != "win32":
        return "window_unsupported"
    user = ctypes.windll.user32
    handle = wintypes.HWND(target.hwnd)
    if _owner(user, handle) != (target.pid, target.thread):
        return "window_lost"
    if user.IsIconic(handle) or not _visible(user, handle):
        return "window_hidden"
    return None


def list_windows() -> list[tuple[str, WindowTarget]]:
    if sys.platform != "win32":
        return []
    user = ctypes.windll.user32
    windows = []
    callback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    @callback
    def visit(hwnd, _):
        handle = wintypes.HWND(hwnd)
        pid, thread = _owner(user, handle)
        if pid and pid != os.getpid() and _visible(user, handle):
            title = ctypes.create_unicode_buffer(512)
            if user.GetWindowTextW(handle, title, len(title)) and title.value.strip():
                windows.append((title.value.strip(), WindowTarget(hwnd, pid, thread)))
        return True

    user.EnumWindows(visit, 0)
    return windows


class WindowCapture:
    def __init__(self, target: WindowTarget):
        from windows_capture import WindowsCapture

        self.closed = Event()
        self._lock = Lock()
        self._size = None
        self._latest = None
        capture = WindowsCapture(window_hwnd=target.hwnd, cursor_capture=False)

        @capture.event
        def on_frame_arrived(frame, _control):
            received = perf_counter()
            bgr = cv2.cvtColor(frame.frame_buffer, cv2.COLOR_BGRA2BGR)
            with self._lock:
                self._size = frame.width, frame.height
                self._latest = bgr, received

        @capture.event
        def on_closed():
            self.closed.set()

        self._control = capture.start_free_threaded()

    @property
    def size(self) -> tuple[int, int] | None:
        with self._lock:
            return self._size

    def finished(self) -> bool:
        return self.closed.is_set() or self._control.is_finished()

    def grab(self, size):
        with self._lock:
            if self._size != size:
                return None
            item, self._latest = self._latest, None
            return item

    def close(self) -> None:
        self._control.stop()
