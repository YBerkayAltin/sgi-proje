import ctypes
from ctypes import wintypes
import sys
from time import perf_counter

import cv2
import numpy as np
from mss import MSS
from mss.models import Monitor
from numpy.typing import NDArray

from safe_frame import CaptureSource

DXCAM_TARGET_FPS = 60


def _monitor_bounds(monitor: Monitor) -> tuple[int, int, int, int]:
    x, y = monitor["left"], monitor["top"]
    return x, y, x + monitor["width"], y + monitor["height"]


def _monitor_handle(bounds):
    find = ctypes.windll.user32.MonitorFromRect
    find.argtypes = [ctypes.POINTER(wintypes.RECT), wintypes.DWORD]
    find.restype = wintypes.HMONITOR
    return find(ctypes.byref(wintypes.RECT(*bounds)), 0)


def _matches_dxgi(output, bounds, handle) -> bool:
    rect = output.desc.DesktopCoordinates
    return (bool(handle) and output.attached_to_desktop and output.hmonitor == handle
            and (rect.left, rect.top, rect.right, rect.bottom) == bounds)


def _find_dxgi_output(candidates, bounds, handle):
    selected = [pair for pair in candidates if _matches_dxgi(pair[1], bounds, handle)]
    if len(selected) != 1:
        raise RuntimeError("Seçilen ekran için tek bir DXGI çıkışı bulunamadı.")
    return selected[0]


class DxcamCapture:
    """DXcam one-shot reader owned by the session's capture thread."""

    def __init__(self, monitor: Monitor, region: Monitor):
        if sys.platform != "win32":
            raise RuntimeError("DXcam için Windows gerekli.")
        import comtypes
        from dxcam import DXCamera
        from dxcam.core.device import Device
        from dxcam.core.output import Output
        from dxcam.util.io import enum_dxgi_adapters, enum_dxgi_outputs

        class SessionCamera(DXCamera):
            def _recover_output(self):
                # DXcam 0.3 may retry indefinitely or bind another output on access loss.
                raise RuntimeError("DXGI çıkışına erişim kayboldu.")

        self.bounds = _monitor_bounds(monitor)
        self.handle = _monitor_handle(self.bounds)
        x, y, right, bottom = _monitor_bounds(region)
        ox, oy, _, _ = self.bounds
        self.shape = (bottom - y, right - x, 3)
        self.camera = None
        self.last_frame = None
        self.last_ticks = 0
        self.received = False
        self.opened_at = perf_counter()
        self.uninitialize = comtypes.CoUninitialize
        comtypes.CoInitialize()
        try:
            outputs = ((adapter, Output(output)) for adapter in enum_dxgi_adapters()
                       for output in enum_dxgi_outputs(adapter))
            adapter, self.output = _find_dxgi_output(outputs, self.bounds, self.handle)
            self.camera = SessionCamera(self.output, Device(adapter), region=(x - ox, y - oy, right - ox, bottom - oy),
                                        output_color="BGR", backend="dxgi")
        except Exception:
            self.close()
            raise

    def grab(self) -> NDArray[np.uint8] | None:
        self.received = False
        self.output.update_desc()
        if not _matches_dxgi(self.output, self.bounds, self.handle):
            raise RuntimeError("DXGI çıkışı veya kaynak boyutu değişti.")
        frame = self.camera.grab(copy=True, new_frame_only=True)
        if frame is not None:
            self.output.update_desc()
            if not _matches_dxgi(self.output, self.bounds, self.handle):
                raise RuntimeError("DXGI çıkışı yakalama sırasında değişti.")
            if frame.shape != self.shape or frame.dtype != np.uint8 or not frame.flags.c_contiguous:
                raise RuntimeError("DXGI kare biçimi veya boyutu geçersiz.")
            self.received = True
            ticks = self.camera._duplicator.latest_frame_ticks
            if ticks > self.last_ticks:
                self.last_ticks = ticks
                if self.last_frame is None or cv2.norm(self.last_frame, frame, cv2.NORM_INF) != 0:
                    self.last_frame = frame
                    return frame
        if self.last_frame is None and perf_counter() - self.opened_at >= 3:
            raise RuntimeError("DXGI ilk kareyi sağlayamadı.")
        return None

    def matches_cached_monitor(self, monitor: Monitor) -> bool:
        """Check the physical display identity without enumerating friendly names."""
        unique_id = monitor.get("unique_id")
        if not unique_id:
            return False
        from mss.windows.gdi import DISPLAY_DEVICEW, EDD_GET_DEVICE_INTERFACE_NAME

        try:
            self.output.update_desc()
            if not _matches_dxgi(self.output, self.bounds, self.handle):
                return False
            display = DISPLAY_DEVICEW()
            display.cb = ctypes.sizeof(display)
            ok = ctypes.windll.user32.EnumDisplayDevicesW(
                ctypes.c_wchar_p(self.output.devicename), 0, ctypes.byref(display), EDD_GET_DEVICE_INTERFACE_NAME)
            return bool(ok and ctypes.wstring_at(ctypes.addressof(display.DeviceID)) == unique_id)
        except (OSError, RuntimeError):
            return False

    def close(self) -> None:
        try:
            if self.camera is not None:
                self.camera.release()
        finally:
            self.camera = self.last_frame = self.output = None
            if self.uninitialize is not None:
                self.uninitialize()
                self.uninitialize = None


def select_monitor(desktop: MSS, number: int | None) -> Monitor:
    if len(desktop.monitors) <= 1:
        raise ValueError("Yakalanabilecek bir monitör bulunamadı.")
    if number is None:
        return desktop.primary_monitor
    if not 1 <= number < len(desktop.monitors):
        raise ValueError("Monitör numarası geçersiz. --list-monitors ile listeleyin.")
    return desktop.monitors[number]


def capture_region(monitor: Monitor, crop: tuple[int, int, int, int] | None) -> Monitor:
    if crop is None:
        return monitor

    x, y, width, height = crop
    if (
        min(x, y) < 0
        or min(width, height) < 1
        or x + width > monitor["width"]
        or y + height > monitor["height"]
    ):
        raise ValueError("Yakalama bölgesi seçilen monitörün sınırları içinde olmalı.")
    return {
        "left": monitor["left"] + x,
        "top": monitor["top"] + y,
        "width": width,
        "height": height,
    }


def capture_bgr(desktop: MSS, region: Monitor) -> NDArray[np.uint8]:
    bgra = np.asarray(desktop.grab(region))
    return cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)


def capture_source(monitor: Monitor, region: Monitor, number: int | None) -> CaptureSource:
    key = monitor.get("unique_id") or monitor.get("name") or number or 0
    return CaptureSource(key, (monitor["left"], monitor["top"], monitor["width"], monitor["height"]),
                         (region["left"], region["top"], region["width"], region["height"]))
