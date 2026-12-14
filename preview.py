import ctypes
import sys
from collections.abc import Callable
from ctypes import wintypes

import cv2
import numpy as np
from mss.models import Monitor
from numpy.typing import NDArray

from change_detection import Rectangle
from metrics import FrameMetrics
from ocr import Polygon
from safe_frame import SafeOutput
from sensitive import SensitiveResult
from sensitive_rules import Status

WINDOW_TITLE = "SensitiveScreenGuard - Yerel test (maskesiz)"
MASKED_WINDOW_TITLE = "SensitiveScreenGuard - Yerel maskeleme testi"
SENSITIVE_STYLES = {
    Status.VERIFIED: ((255, 90, 185), "Dogrulandi"),
    Status.CANDIDATE: ((255, 210, 30), "Aday"),
    Status.SUSPECTED: ((40, 80, 255), "Supheli"),
}


def open_preview(monitor: Monitor, position: tuple[int, int] | None, *, title: str = WINDOW_TITLE) -> None:
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    x, y = position if position is not None else (monitor["left"] + 32, monitor["top"] + 32)
    cv2.moveWindow(title, x, y)

    if sys.platform == "win32":
        user32 = ctypes.WinDLL("user32")
        user32.FindWindowW.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR)
        user32.FindWindowW.restype = wintypes.HWND
        user32.SetWindowDisplayAffinity.argtypes = (wintypes.HWND, wintypes.DWORD)
        user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
        window = user32.FindWindowW(None, title)
        if window and user32.SetWindowDisplayAffinity(window, 0x11):  # WDA_EXCLUDEFROMCAPTURE
            return

    print("Önizlemeyi yakalamamak için pencereyi yakalama alanı dışında tutun.", file=sys.stderr)


def fit_preview(frame: NDArray[np.uint8], monitor: Monitor) -> NDArray[np.uint8]:
    height, width = frame.shape[:2]
    max_width = max(1, min(960, monitor["width"] - 100))
    max_height = max(1, min(640, monitor["height"] - 150))
    ratio = min(1.0, max_width / width, max_height / height)
    if ratio < 1:
        return cv2.resize(frame, (max(1, round(width * ratio)), max(1, round(height * ratio))),
                          interpolation=cv2.INTER_AREA)
    return frame


def display_image(title: str, image: NDArray[np.uint8], handle_key: Callable[[int], None] | None = None) -> bool:
    cv2.imshow(title, image)
    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), ord("Q")):
        return False
    if handle_key is not None and key != 0xFF:
        handle_key(key)
    try:
        return cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        # On HighGUI's Win32 backend a closed window may no longer have a handle.
        return False


def show_preview(
    frame: NDArray[np.uint8], regions: list[Rectangle], metrics: FrameMetrics, monitor: Monitor,
    *, ocr_status: str = "", text_polygons: tuple[Polygon, ...] = (),
    sensitive: SensitiveResult | None = None, frame_id: int | None = None,
    handle_key: Callable[[int], None] | None = None,
) -> bool:
    height, width = frame.shape[:2]
    view = fit_preview(frame, monitor)
    active = sensitive if sensitive and sensitive.frame_id == frame_id and not sensitive.ocr_failed else None
    hud_height = 52 + (24 if ocr_status else 0) + (24 if active else 0)
    min_width = 560 if ocr_status or active else 490
    display = cv2.copyMakeBorder(view, hud_height, 0, 0, max(0, min_width - view.shape[1]),
                                cv2.BORDER_CONSTANT, value=(24, 24, 24))
    scale_x, scale_y = view.shape[1] / width, view.shape[0] / height
    image_view = display[hud_height:, :view.shape[1]]
    for x, y, box_width, box_height in regions:
        cv2.rectangle(image_view, (int(x * scale_x), int(y * scale_y)),
                      (int((x + box_width - 1) * scale_x), int((y + box_height - 1) * scale_y)),
                      (0, 255, 0), 2)
    if text_polygons:
        polygons = np.asarray(text_polygons, dtype=np.float64)
        polygons *= (scale_x, scale_y)
        cv2.polylines(image_view, polygons.astype(np.int32), True, (0, 170, 255), 2)

    hits = tuple(hit for hit in active.findings if hit.status in SENSITIVE_STYLES) if active else ()
    for hit in hits:
        x, y, w, h = hit.bounds
        left, top = int(x * scale_x), int(y * scale_y)
        right, bottom = int((x + w - 1) * scale_x), int((y + h - 1) * scale_y)
        color, state = SENSITIVE_STYLES[hit.status]
        cv2.rectangle(image_view, (left, top), (right, bottom), color, 2)
        label_y = top - 5 if top >= 17 else min(image_view.shape[0] - 2, top + 15)
        cv2.putText(image_view, f"{hit.category} | {state}", (left, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
    fps = f"{metrics.fps:.1f}" if metrics.fps is not None else "--"
    lines = (
        f"FPS: {fps}    Bolge: {metrics.region_count}    Degisim: {metrics.changed_ratio:.1%}",
        f"Toplam: {metrics.total_ms:.1f} ms    Yakalama: {metrics.capture_ms:.1f} ms"
        f"    Fark: {metrics.comparison_ms:.1f} ms    Q: Cikis",
    )
    if ocr_status:
        lines += (ocr_status,)
    if active:
        lines += (f"Hassas: {len(hits)} bolge | {active.elapsed_ms:.2f} ms",)
    for index, line in enumerate(lines):
        cv2.putText(display, line, (10, 20 + index * 21), cv2.FONT_HERSHEY_SIMPLEX,
                    0.46, (245, 245, 245), 1, cv2.LINE_AA)

    return display_image(WINDOW_TITLE, display, handle_key)


def show_masked_preview(output: SafeOutput, fps: float | None, monitor: Monitor) -> bool:
    view = fit_preview(output.image, monitor)
    display = cv2.copyMakeBorder(view, 78, 0, 0, max(0, 580 - view.shape[1]),
                                 cv2.BORDER_CONSTANT, value=(24, 24, 24))
    capture_rate = f"{fps:.1f}" if fps is not None else "--"
    displayed = f"islenmis kare #{output.frame_id}" if output.frame_id is not None else "siyah bekleme goruntusu"
    ocr_state = f" | OCR #{output.pending_id}" if output.pending_id is not None else ""
    failure = f" | adim: {output.failure}" if output.failure else ""
    lines = [f"{output.state}{ocr_state}{failure} | {displayed}", f"Yakalama: {capture_rate} FPS | Q: Cikis"]
    if output.metrics:
        metrics = output.metrics
        gap = f"{metrics.update_ms:.0f} ms" if metrics.update_ms is not None else "--"
        lines.append(f"Maske: {metrics.mask_count} ({metrics.mask_ms:.2f} ms) | "
                     f"OCR dahil: {metrics.total_ms:.0f} ms | Guncelleme: {gap}")
    for index, line in enumerate(lines):
        cv2.putText(display, line, (10, 20 + index * 21), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (245, 245, 245), 1, cv2.LINE_AA)
    return display_image(MASKED_WINDOW_TITLE, display)
