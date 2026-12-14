"""Compare desktop capture on one synthetic fullscreen fixture."""
from argparse import ArgumentParser
import ctypes
from ctypes.wintypes import HWND, POINT, UINT
from importlib.metadata import version
import json
import re
from threading import Event, Thread, Timer
from time import perf_counter, sleep
import traceback

from bench_common import Monitor, RESULTS, stats

import cv2
import dxcam
from mss import MSS
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QApplication, QWidget

from capture import capture_bgr, capture_region
from windows_gpu import AdapterCounters


BG = QColor(27, 51, 83)
SIZES = ((1280, 720), (1920, 1080), (2560, 1440), (3840, 2160))


class Fixture(QWidget):
    def __init__(self):
        super().__init__(None, Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.setWindowTitle("SensitiveScreenGuard – Sentetik yakalama deneyi")
        self.setCursor(Qt.CursorShape.BlankCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.times = []
        self.timer = QTimer(self, timerType=Qt.TimerType.PreciseTimer)
        self.timer.setInterval(5)
        self.timer.timeout.connect(self.update)

    def paintEvent(self, event):
        i = len(self.times)
        with QPainter(self) as painter:
            painter.fillRect(self.rect(), BG)
            for bit in range(16):
                color = Qt.GlobalColor.white if i & (1 << bit) else Qt.GlobalColor.black
                painter.fillRect(16 + 12 * bit, 16, 10, 12, color)
            painter.fillRect(220, 16, 10, 12, Qt.GlobalColor.black)
            painter.fillRect(232, 16, 10, 12, Qt.GlobalColor.white)
            painter.fillRect(50 + 3 * (i % 180), 180, 150, 100, QColor(50, 160, 180))
        self.times.append(perf_counter())


def sample_id(image, dpr):
    h, w = image.shape[:2]
    guards = [tuple(image[row, col]) for row, col in ((h - 17, w - 17), (h - 17, 17), (17, w - 17))]
    uniform = all(guard == guards[0] for guard in guards)
    b, g, r = map(int, guards[0])
    if not uniform or not b > g > r:
        raise RuntimeError(f"Sentetik arka plan doğrulanamadı. uniform={uniform} blue_bias={b > g > r}")
    top = round(21 * dpr)
    low = int(image[top, round(224 * dpr), 0])
    high = int(image[top, round(236 * dpr), 0])
    bits = [int(image[top, round((20 + bit * 12) * dpr), 0]) for bit in range(16)]
    if high - low < 40 or any(min(abs(bit - low), abs(bit - high)) > 3 for bit in bits):
        raise RuntimeError("Sentetik kare işaretçisi okunamadı.")
    return sum((2 * bit > low + high) << i for i, bit in enumerate(bits))


def output_for(monitor):
    outputs = dxcam.output_info()
    tag = f"Res:{(monitor['width'], monitor['height'])}"
    matches = [line for line in outputs.splitlines() if tag in line and "Primary:True" in line]
    if len(matches) != 1:
        raise RuntimeError(f"Birincil DXGI çıkışı eşleştirilemedi. {outputs}")
    device, output = map(int, re.findall(r"\[(\d+)\]", matches[0]))
    return device, output


def fixture_visible(hwnd, region):
    find = ctypes.windll.user32.WindowFromPoint
    find.argtypes, find.restype = [POINT], HWND
    root = ctypes.windll.user32.GetAncestor
    root.argtypes, root.restype = [HWND, UINT], HWND
    x, y, w, h = (region[k] for k in ("left", "top", "width", "height"))
    return all(root(find(POINT(x + a, y + b)), 2) == hwnd
               for a, b in ((17, 17), (w-17, 17), (17, h-17), (w-17, h-17), (w//2, h//2)))


def run_case(desktop, camera, monitor, size, target, moving, backend, seconds, fixture, dpr, active, counters):
    region = capture_region(monitor, (0, 0, *size))
    if not fixture_visible(fixture.hwnd, region):
        raise RuntimeError("Sentetik pencere yakalama alanının önünde değil.")
    frames, acquire = [], []
    is_dx = backend == "dxcam"
    previous = None
    prior_timestamp = None
    rejected_startup = 0
    video_mode = True
    watchdog = None
    original = camera._grab_into

    def grab_into(*args, **kwargs):
        started = perf_counter()
        result = original(*args, **kwargs)
        acquire.append(((perf_counter() - started) * 1000, result[0]))
        return result

    try:
        with Monitor(counters) as resource:
            if is_dx:
                camera._grab_into = grab_into
                camera.start(region=(0, 0, *size), target_fps=target, video_mode=video_mode)
                watchdog = Timer(seconds + 1.8, camera.stop)
                watchdog.start()
            start = perf_counter()
            end = start + seconds
            tick = start
            while perf_counter() < end and active.is_set():
                if not is_dx:
                    sleep(max(0, tick - perf_counter()))
                if not fixture_visible(fixture.hwnd, region):
                    raise RuntimeError("Yakalama sırasında sentetik pencere örtüldü.")
                started = perf_counter()
                if is_dx:
                    packet = camera.get_latest_frame(with_timestamp=True)
                    if packet is None:
                        break
                    image, source_ts = packet
                else:
                    image, source_ts = capture_bgr(desktop, region), None
                received = perf_counter()
                if received >= end or not active.is_set():
                    break
                try:
                    index = sample_id(image, dpr)
                except RuntimeError:
                    if is_dx and not frames and received - start < 0.35:
                        rejected_startup += 1
                        continue
                    raise
                paint = fixture.times[index] if index < len(fixture.times) else None
                pixel_duplicate = previous is not None and cv2.norm(previous, image, cv2.NORM_INF) == 0
                source_duplicate = source_ts == prior_timestamp if source_ts is not None and prior_timestamp is not None else None
                frames.append({"receipt_s": received - start, "read_ms": (received - started) * 1000,
                               "present_timestamp_s": source_ts, "pixel_duplicate": pixel_duplicate,
                               "timestamp_duplicate": source_duplicate, "scene_id": index,
                               "paint_to_read_ms": (received - paint) * 1000 if paint else None,
                               "present_to_read_ms": (received - source_ts) * 1000 if source_ts else None})
                previous, prior_timestamp = image, source_ts
                if not is_dx:
                    tick += 1 / target
                    tick += max(0, int((perf_counter() - tick) * target)) / target
    finally:
        if watchdog is not None:
            watchdog.cancel()
            watchdog.join()
        if is_dx:
            camera.stop()
            camera._grab_into = original
    if not active.is_set() or not frames:
        raise RuntimeError("Sentetik pencere odağı kayboldu veya hiç geçerli kare alınamadı.")
    delivered = len(frames)
    ids = sorted({f["scene_id"] for f in frames})
    duplicates = sum(f["pixel_duplicate"] for f in frames)
    timestamp_duplicates = sum(f["timestamp_duplicate"] is True for f in frames)
    return {"type": "capture", "backend": backend, "size": size, "motion": moving,
            "video_mode": video_mode if is_dx else None, "target_fps": target, "seconds": seconds,
            "rejected_startup_frames": rejected_startup,
            "delivered": delivered, "delivered_fps": delivered / seconds,
            "pixel_duplicates": duplicates, "timestamp_duplicates": timestamp_duplicates if is_dx else None,
            "new_pixel_frames_after_first": delivered - duplicates - 1,
            "new_pixel_fps": (delivered - duplicates - 1) / seconds,
            "unseen_paints_between_observed_ids": ids[-1] - ids[0] + 1 - len(ids),
            "target_slots_without_delivery": max(0, round(seconds * target) - delivered),
            "read_ms": stats(f["read_ms"] for f in frames),
            "dxgi_acquire_ms": stats(a for a, got_frame in acquire if got_frame),
            "paint_to_read_ms": stats(f["paint_to_read_ms"] for f in frames
                                      if f["paint_to_read_ms"] is not None and not f["pixel_duplicate"]),
            "frames": frames, "dxgi_capture_attempts": acquire, "resources": resource.data}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=4)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    app = QApplication([])
    screen = app.primaryScreen()
    fixture = Fixture()
    fixture.showFullScreen()
    fixture.raise_()
    fixture.hwnd = int(fixture.winId())
    dpr = fixture.devicePixelRatioF()
    refresh = screen.refreshRate()
    active = Event()
    ready = Event()
    error = []

    switch = QTimer(fixture, interval=20)

    def run():
        try:
            with destination.open("w", encoding="utf-8") as file, MSS() as desktop:
                def log(row):
                    print(json.dumps(row), file=file, flush=True)

                monitor = desktop.primary_monitor
                device, output = output_for(monitor)
                log({"type": "environment", "mss": version("mss"), "dxcam": version("dxcam"), "monitor": monitor,
                     "dpi_scale": dpr, "refresh_hz": refresh, "device_info": dxcam.device_info(),
                     "output_info": dxcam.output_info(), "device": device, "output": output})
                active.set()
                with dxcam.create(device_idx=device, output_idx=output, backend="dxgi", output_color="BGR") as camera:
                    luid = camera._device.desc.AdapterLuid
                    key = f"luid_0x{luid.HighPart & 0xffffffff:08X}_0x{luid.LowPart:08X}"
                    log({"type": "adapter", "capture_luid": key, "name": camera._device.description})
                    counters = AdapterCounters(key)
                    for size in (SIZES[:1] if args.pilot else SIZES):
                        if size[0] > monitor["width"] or size[1] > monitor["height"]:
                            log({"type": "skip", "size": size, "reason": "monitor_bounds"})
                            continue
                        for target in ((60,) if args.pilot else (30, 60, 120)):
                            if target > refresh + 1:
                                log({"type": "skip", "size": size, "target_fps": target, "reason": "refresh_rate"})
                                continue
                            for moving in (False, True):
                                for repetition in range(args.repeat):
                                    for backend in (("mss", "dxcam") if repetition % 2 == 0 else ("dxcam", "mss")):
                                        ready.clear()
                                        next_scene[:] = [moving]
                                        if not ready.wait(2):
                                            raise RuntimeError("Sahne geçişi zaman aşımı.")
                                        sleep(0.18)
                                        data = run_case(desktop, camera, monitor, size, target, moving, backend,
                                                        args.seconds, fixture, dpr, active, counters)
                                        log({"repetition": repetition, **data})
                    counters.close()
                log({"type": "complete"})
        except Exception:
            error.append(traceback.format_exc())
        finally:
            next_scene[:] = [None]

    next_scene = []
    destination = RESULTS / ("capture_pilot.jsonl" if args.pilot else "capture.jsonl")

    def change_scene():
        if not next_scene:
            return
        moving = next_scene.pop()
        if moving is None:
            app.quit()
            return
        fixture.timer.stop()
        fixture.repaint()
        if moving:
            fixture.timer.start()
        ready.set()

    switch.timeout.connect(change_scene)
    switch.start()
    thread = Thread(target=run, daemon=True)
    QTimer.singleShot(600, thread.start)
    app.exec()
    active.clear()
    thread.join()
    if error:
        with destination.open("a", encoding="utf-8") as file:
            print(json.dumps({"type": "error", "detail": error[0]}), file=file)
        raise RuntimeError(error[0])


if __name__ == "__main__":
    main()
