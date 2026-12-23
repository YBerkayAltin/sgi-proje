import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import logging
import sys
from time import perf_counter

import cv2
import numpy as np
from mss import MSS, ScreenShotError
from mss.models import Monitor
from numpy.typing import NDArray

from safe_frame import CaptureSource

_log = logging.getLogger(__name__)
DXCAM_TARGET_FPS = 60


class _DXGI_OUTDUPL_MOVE_RECT(ctypes.Structure):
    _fields_ = [
        ("SourcePoint", wintypes.POINT),
        ("DestinationRect", wintypes.RECT),
    ]


@dataclass(frozen=True)
class DxgiMoveRect:
    source: tuple[int, int]
    destination: tuple[int, int, int, int]

    @property
    def shift(self) -> tuple[int, int]:
        return self.destination[0] - self.source[0], self.destination[1] - self.source[1]


@dataclass(frozen=True)
class DxgiFrameMetadata:
    dirty_rects: tuple[tuple[int, int, int, int], ...] = ()
    move_rects: tuple[DxgiMoveRect, ...] = ()


def _clip_rect_to_region(left: int, top: int, right: int, bottom: int,
                         offset: tuple[int, int], size: tuple[int, int]) -> tuple[int, int, int, int] | None:
    ox, oy = offset
    width, height = size
    x0 = max(0, left - ox)
    y0 = max(0, top - oy)
    x1 = min(width, right - ox)
    y1 = min(height, bottom - oy)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1 - x0, y1 - y0


def _extract_dxgi_metadata(duplicator, offset: tuple[int, int], size: tuple[int, int]) -> DxgiFrameMetadata:
    """Query DXGI native move/dirty rects while the acquired desktop frame is still held."""
    if duplicator is None:
        return DxgiFrameMetadata()
    move_rects: list[DxgiMoveRect] = []
    dirty_rects: list[tuple[int, int, int, int]] = []
    try:
        get_moves = getattr(duplicator, "GetFrameMoveRects", None)
        if get_moves is not None:
            buf_size = ctypes.c_uint(0)
            try:
                get_moves(0, None, ctypes.byref(buf_size))
            except Exception:
                pass
            if buf_size.value >= ctypes.sizeof(_DXGI_OUTDUPL_MOVE_RECT):
                count = buf_size.value // ctypes.sizeof(_DXGI_OUTDUPL_MOVE_RECT)
                buf = (_DXGI_OUTDUPL_MOVE_RECT * count)()
                actual = ctypes.c_uint(0)
                get_moves(buf_size.value, buf, ctypes.byref(actual))
                for i in range(actual.value // ctypes.sizeof(_DXGI_OUTDUPL_MOVE_RECT)):
                    item = buf[i]
                    dst = item.DestinationRect
                    clipped = _clip_rect_to_region(dst.left, dst.top, dst.right, dst.bottom, offset, size)
                    if clipped is not None:
                        dx = dst.left - item.SourcePoint.x
                        dy = dst.top - item.SourcePoint.y
                        move_rects.append(DxgiMoveRect((clipped[0] - dx, clipped[1] - dy), clipped))

        get_dirty = getattr(duplicator, "GetFrameDirtyRects", None)
        if get_dirty is not None:
            buf_size = ctypes.c_uint(0)
            try:
                get_dirty(0, None, ctypes.byref(buf_size))
            except Exception:
                pass
            if buf_size.value >= ctypes.sizeof(wintypes.RECT):
                count = buf_size.value // ctypes.sizeof(wintypes.RECT)
                buf = (wintypes.RECT * count)()
                actual = ctypes.c_uint(0)
                get_dirty(buf_size.value, buf, ctypes.byref(actual))
                for i in range(actual.value // ctypes.sizeof(wintypes.RECT)):
                    rect = buf[i]
                    clipped = _clip_rect_to_region(rect.left, rect.top, rect.right, rect.bottom, offset, size)
                    if clipped is not None:
                        dirty_rects.append(clipped)
    except Exception:
        _log.debug("DXGI dirty/move rect sorgusu atlandı.", exc_info=True)
        return DxgiFrameMetadata()
    return DxgiFrameMetadata(tuple(dirty_rects), tuple(move_rects))


def dominant_move_shift(metadata: DxgiFrameMetadata) -> tuple[int, int] | None:
    """Return a single axis-aligned scroll shift if all DXGI move rects agree on it."""
    if not metadata.move_rects:
        return None
    shifts = {rect.shift for rect in metadata.move_rects}
    if len(shifts) != 1:
        return None
    dx, dy = shifts.pop()
    if bool(dx) == bool(dy):
        return None
    return dx, dy
_LEVELS = np.arange(256, dtype=np.float32) / 255
_SRGB_TO_LINEAR = np.rint(np.where(_LEVELS <= .04045, _LEVELS / 12.92,
                                    ((_LEVELS + .055) / 1.055) ** 2.4) * 255).astype(np.uint8)
_LINEAR_TO_SRGB = np.rint(np.where(_LEVELS <= .0031308, _LEVELS * 12.92,
                                    1.055 * np.power(_LEVELS, 1 / 2.4) - .055) * 255).astype(np.uint8)


def _linear_dxcam_frame(frame: NDArray[np.uint8], reference: NDArray[np.uint8]) -> bool | None:
    """Use aligned MSS pixels to distinguish a linear DXGI frame from ordinary BGR."""
    if frame.shape != reference.shape:
        return None
    dx = frame[::8, ::8].astype(np.int16)
    sdr = reference[::8, ::8]
    midtones = (sdr >= 24) & (sdr <= 232)
    if np.count_nonzero(midtones) < 2048:
        return None
    direct = np.mean((np.abs(dx - sdr.astype(np.int16)) <= 4)[midtones])
    linear = np.mean((np.abs(dx - _SRGB_TO_LINEAR[sdr].astype(np.int16)) <= 4)[midtones])
    if linear >= .7 and linear > direct + .4:
        return True
    if direct >= .7 and direct > linear + .4:
        return False
    return None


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

        self.bounds = _monitor_bounds(monitor)
        self.handle = _monitor_handle(self.bounds)
        x, y, right, bottom = _monitor_bounds(region)
        ox, oy, _, _ = self.bounds
        region_offset = (x - ox, y - oy)
        region_size = (right - x, bottom - y)

        self.shape = (bottom - y, right - x, 3)
        self.region = dict(region)
        self.camera = None
        self.last_frame = None
        self.output = None
        self.last_ticks = 0
        self.last_metadata = DxgiFrameMetadata()
        self._linear_color: bool | None = None
        self._next_color_check = 0.0
        self.received = False
        self.opened_at = perf_counter()
        self.uninitialize = None

        _RPC_E_CHANGED_MODE = -2147417850
        try:
            hr = ctypes.windll.ole32.CoInitializeEx(None, 0)  # COINIT_MULTITHREADED
            if hr in (0, 1):  # S_OK or S_FALSE
                self.uninitialize = ctypes.windll.ole32.CoUninitialize
            elif hr != _RPC_E_CHANGED_MODE:
                comtypes.CoInitialize()
                self.uninitialize = comtypes.CoUninitialize
        except Exception:
            try:
                comtypes.CoInitialize()
                self.uninitialize = comtypes.CoUninitialize
            except Exception:
                self.uninitialize = None
        try:
            from dxcam import DXCamera
            from dxcam.core.device import Device
            from dxcam.core.output import Output
            from dxcam.util.io import enum_dxgi_adapters, enum_dxgi_outputs

            class SessionCamera(DXCamera):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    self.last_metadata = DxgiFrameMetadata()

                def _recover_output(self):
                    # DXcam 0.3 may retry indefinitely or bind another output on access loss.
                    raise RuntimeError("DXGI çıkışına erişim kayboldu.")

                def _acquire_new_frame(self, *args, **kwargs):
                    acquired = super()._acquire_new_frame(*args, **kwargs)
                    if acquired:
                        dupl = getattr(getattr(self, "_duplicator", None), "duplicator", None)
                        self.last_metadata = _extract_dxgi_metadata(dupl, region_offset, region_size)
                    return acquired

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
            ticks = self.camera._duplicator.latest_frame_ticks
            if self.last_frame is None and not np.any(frame):
                # DXGI can yield an empty surface before the first desktop update.
                self.last_ticks = max(self.last_ticks, ticks)
            elif ticks > self.last_ticks:
                self.received = True
                self.last_ticks = ticks
                if self._linear_color is None and perf_counter() >= self._next_color_check:
                    self._next_color_check = perf_counter() + 1
                    try:
                        with MSS() as desktop:
                            reference = capture_bgr(desktop, self.region)
                        self._linear_color = _linear_dxcam_frame(frame, reference)
                    except (ScreenShotError, OSError, ValueError, cv2.error):
                        pass
                if self._linear_color:
                    frame = cv2.LUT(frame, _LINEAR_TO_SRGB)
                if self.last_frame is None or cv2.norm(self.last_frame, frame, cv2.NORM_INF) != 0:
                    self.last_frame = frame
                    self.last_metadata = getattr(self.camera, "last_metadata", DxgiFrameMetadata())
                    return frame
            else:
                self.received = True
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
