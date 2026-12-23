"""Lightweight background preview grabber for unmasked pre-start source preview."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import sys
from threading import Event, Lock, Thread
from time import perf_counter

import cv2
import numpy as np
from mss import MSS, ScreenShotError
from numpy.typing import NDArray

from capture import capture_bgr
from capture_session import SourceChoice, resolve_source
from window_capture import WindowCapture, WindowTarget, window_state

MAX_PREVIEW_WIDTH = 1280
IDLE_PREVIEW_INTERVAL = 0.25  # ~4 FPS


@dataclass(frozen=True)
class IdlePreviewSnapshot:
    choice: SourceChoice | None = None
    frame: NDArray[np.uint8] | None = None
    region: tuple[int, int, int, int] | None = None
    status: str = "idle"
    captured_at: float | None = None


def _downscale_preview(frame: NDArray[np.uint8]) -> NDArray[np.uint8]:
    height, width = frame.shape[:2]
    if width <= MAX_PREVIEW_WIDTH:
        return np.ascontiguousarray(frame)
    scale = MAX_PREVIEW_WIDTH / float(width)
    resized = cv2.resize(frame, (MAX_PREVIEW_WIDTH, max(1, int(round(height * scale)))),
                         interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(resized)


def _grab_window_printwindow(target: WindowTarget) -> NDArray[np.uint8] | None:
    """Fast GDI PrintWindow snapshot that avoids spawning a WGC border for pre-start preview."""
    if sys.platform != "win32":
        return None
    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
    hwnd = wintypes.HWND(target.hwnd)
    rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None
    width = rect.right - rect.left
    height = rect.bottom - rect.top
    if width < 2 or height < 2:
        return None

    hwnd_dc = user32.GetWindowDC(hwnd)
    if not hwnd_dc:
        return None
    mem_dc = 0
    bitmap = 0
    old_obj = 0
    try:
        mem_dc = gdi32.CreateCompatibleDC(hwnd_dc)
        if not mem_dc:
            return None
        bitmap = gdi32.CreateCompatibleBitmap(hwnd_dc, width, height)
        if not bitmap:
            return None
        old_obj = gdi32.SelectObject(mem_dc, bitmap)
        # PW_RENDERFULLCONTENT (0x00000002) captures DWM/hardware-accelerated windows on Win10/11.
        ok = user32.PrintWindow(hwnd, mem_dc, 2)
        if not ok:
            ok = user32.PrintWindow(hwnd, mem_dc, 0)
        if not ok:
            return None

        class _BITMAPINFOHEADER(ctypes.Structure):
            _fields_ = [
                ("biSize", wintypes.DWORD),
                ("biWidth", wintypes.LONG),
                ("biHeight", wintypes.LONG),
                ("biPlanes", wintypes.WORD),
                ("biBitCount", wintypes.WORD),
                ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD),
                ("biXPelsPerMeter", wintypes.LONG),
                ("biYPelsPerMeter", wintypes.LONG),
                ("biClrUsed", wintypes.DWORD),
                ("biClrImportant", wintypes.DWORD),
            ]

        bmi = _BITMAPINFOHEADER()
        bmi.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.biWidth = width
        bmi.biHeight = -height  # top-down DIB
        bmi.biPlanes = 1
        bmi.biBitCount = 32
        bmi.biCompression = 0  # BI_RGB

        buf = np.empty((height, width, 4), dtype=np.uint8)
        lines = gdi32.GetDIBits(
            mem_dc, bitmap, 0, height,
            buf.ctypes.data_as(ctypes.c_void_p),
            ctypes.byref(bmi), 0,
        )
        if lines != height:
            return None
        bgr = cv2.cvtColor(buf, cv2.COLOR_BGRA2BGR)
        # Reject blank black surfaces so caller can fall back to WGC if needed.
        if not np.any(bgr[::8, ::8]):
            return None
        return _downscale_preview(bgr)
    except Exception:
        return None
    finally:
        if old_obj and mem_dc:
            gdi32.SelectObject(mem_dc, old_obj)
        if bitmap:
            gdi32.DeleteObject(bitmap)
        if mem_dc:
            gdi32.DeleteDC(mem_dc)
        if hwnd_dc:
            user32.ReleaseDC(hwnd, hwnd_dc)


class IdlePreviewGrabber:
    """Grabs low-FPS unmasked preview frames strictly for the control panel before Start."""

    def __init__(self, interval: float = IDLE_PREVIEW_INTERVAL) -> None:
        self._interval = interval
        self._lock = Lock()
        self._wake = Event()
        self._stop = Event()
        self._target: SourceChoice | None = None
        self._snapshot = IdlePreviewSnapshot()
        self._window_capture: WindowCapture | None = None
        self._window_target: WindowTarget | None = None
        self._thread = Thread(target=self._run, name="IdlePreviewGrabber", daemon=True)
        self._thread.start()

    def set_target(self, choice: SourceChoice | None) -> None:
        with self._lock:
            changed = choice != self._target
            self._target = choice
            if choice is None or changed:
                self._snapshot = IdlePreviewSnapshot(choice=choice)
        if choice is None or changed:
            self._wake.set()

    def request_refresh(self) -> None:
        self._wake.set()

    def snapshot(self) -> IdlePreviewSnapshot:
        with self._lock:
            return self._snapshot

    def close(self) -> None:
        with self._lock:
            self._target = None
            self._snapshot = IdlePreviewSnapshot()
        self._stop.set()
        self._wake.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._release_window_capture()

    def _release_window_capture(self) -> None:
        cap = self._window_capture
        self._window_capture = None
        self._window_target = None
        if cap is not None:
            try:
                cap.close()
            except Exception:
                pass

    def _grab_once(self, choice: SourceChoice) -> IdlePreviewSnapshot:
        if choice.window is not None:
            state = window_state(choice.window)
            if state is not None:
                self._release_window_capture()
                return IdlePreviewSnapshot(choice=choice, status=state)
            frame = _grab_window_printwindow(choice.window)
            if frame is not None:
                self._release_window_capture()
                return IdlePreviewSnapshot(choice=choice, frame=frame, status="ok", captured_at=perf_counter())
            # Fallback to WGC only if PrintWindow returned nothing/black.
            try:
                if self._window_target is not choice.window or (
                        self._window_capture is not None and self._window_capture.finished()):
                    self._release_window_capture()
                    self._window_capture = WindowCapture(choice.window)
                    self._window_target = choice.window
                size = self._window_capture.size
                if size is not None:
                    item = self._window_capture.grab(size)
                    if item is not None:
                        bgr, ts = item
                        return IdlePreviewSnapshot(choice=choice, frame=_downscale_preview(bgr),
                                                   status="ok", captured_at=ts)
                # Keep previous frame for the same window if WGC hasn't delivered a new one yet.
                with self._lock:
                    prev = self._snapshot
                if prev.choice == choice and prev.frame is not None:
                    return prev
                return IdlePreviewSnapshot(choice=choice, status="waiting")
            except Exception:
                self._release_window_capture()
                return IdlePreviewSnapshot(choice=choice, status="window_capture")

        self._release_window_capture()
        try:
            _, region = resolve_source(choice)
        except (ScreenShotError, OSError, ValueError):
            return IdlePreviewSnapshot(choice=choice, status="source")
        region_tuple = (region["left"], region["top"], region["width"], region["height"])
        try:
            with MSS() as desktop:
                frame = capture_bgr(desktop, region)
            return IdlePreviewSnapshot(choice=choice, frame=_downscale_preview(frame),
                                       region=region_tuple, status="ok", captured_at=perf_counter())
        except (ScreenShotError, OSError, ValueError, cv2.error):
            return IdlePreviewSnapshot(choice=choice, region=region_tuple, status="capture")

    def _run(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                target = self._target
            if target is None:
                self._release_window_capture()
                self._wake.wait(timeout=0.5)
                self._wake.clear()
                continue
            snap = self._grab_once(target)
            with self._lock:
                if self._target == target:
                    self._snapshot = snap
            self._wake.wait(timeout=self._interval)
            self._wake.clear()
        self._release_window_capture()
