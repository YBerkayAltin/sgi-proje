"""Numeric Windows timing, resource and endurance probes on the Stage 8 synthetic windows."""
from time import perf_counter

BOOT = perf_counter()

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
from statistics import fmean, median
from threading import get_native_id
from unittest.mock import patch

import numpy as np
import psutil
import cv2
from mss import MSS, ScreenShotError
from PySide6.QtCore import QEventLoop, QPoint, QSize, Qt, QTimer
from PySide6.QtGui import QCursor, QImage
from PySide6.QtWidgets import QApplication

import capture_session
from capture import capture_bgr, select_monitor
from capture_session import CaptureSession, SourceChoice
from config import OcrConfig
from gui import ControlWindow
from masking import MaskPolicy
from metrics import FpsMeter
from ocr_worker import OcrWorker
from regional import RegionalConfig
from robustness import motion
from safe_frame import FrameState, SafeFrameManager
from share_window import ShareWindow
from stage8_desktop import Browser, Fixture, client_origin, run, wait_for
import stage8_desktop


def report(kind, **values):
    print(json.dumps({"stage9": kind, **values}, ensure_ascii=True), flush=True)


def stats(samples):
    if not samples:
        return None
    return {"n": len(samples), "mean": fmean(samples), "median": median(samples),
            "p95": float(np.percentile(samples, 95))}


def event_wait(ms):
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


class Probe:
    def __init__(self, stack, *, verbose=True, cursor_only=False):
        self.origin = perf_counter()
        self.process = psutil.Process()
        self.main_id = get_native_id()
        self.capture_id = None
        self.samples = defaultdict(list)
        self.capture_times = []
        self.jobs = {}
        self.approvals = 0
        self.rejections = 0
        self.ocr_errors = 0
        self.started = None
        self.last_resource = {}
        self.resource_samples = []
        self.prior = {}
        self.verbose = verbose
        self.cursor_only = cursor_only

        self.clock(stack, capture_session, "resolve_source", "source_ms")
        self.clock(stack, capture_session, "capture_bgr", "mss_ms")
        self.clock(stack, capture_session, "share_overlaps", "overlap_ms")
        self.clock(stack, ControlWindow, "refresh", "gui_refresh_ms")
        self.clock(stack, ShareWindow, "paintEvent", "qt_paint_ms")
        self.tap(stack, FpsMeter, "measure", self.captured)
        self.tap(stack, OcrWorker, "submit", self.sent)
        self.tap(stack, OcrWorker, "poll", self.received)
        self.tap(stack, SafeFrameManager, "complete", self.approved)
        self.tap(stack, ControlWindow, "start_capture", self.start_capture)
        self.tap(stack, ShareWindow, "paintEvent", self.painted)

    def clock(self, stack, owner, attr, label):
        original = getattr(owner, attr)

        def timed(*args, **kwargs):
            start = perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                self.samples[label].append((perf_counter()-start)*1000)

        stack.enter_context(patch.object(owner, attr, timed))

    @staticmethod
    def tap(stack, owner, attr, callback):
        original = getattr(owner, attr)

        def observed(*args, **kwargs):
            start = perf_counter()
            result = original(*args, **kwargs)
            callback(start, perf_counter(), result, *args, **kwargs)
            return result

        stack.enter_context(patch.object(owner, attr, observed))

    def start_capture(self, begin, end, result, control):
        self.started = begin
        report("capture_start", app_to_action_ms=(begin-BOOT)*1000)

    def app_ready(self):
        report("app_ready", python_to_qt_ms=(perf_counter()-BOOT)*1000)

    def captured(self, begin, end, result, meter, now):
        self.capture_id = get_native_id()
        self.capture_times.append(now)
        if self.started is not None:
            report("first_capture", from_action_ms=(now-self.started)*1000)
            self.started = None

    def sent(self, begin, end, result, worker, ident, captured, image, regions=None, **kwargs):
        if result:
            self.jobs[ident] = {"submitted_at": begin, "capture_to_submit_ms": (begin-captured)*1000,
                                "submit_ms": (end-begin)*1000, "regional": regions is not None}

    def received(self, begin, end, scan, *args, **kwargs):
        if scan is None:
            return
        record = self.jobs.pop(scan.frame_id, {})
        submitted = record.get("submitted_at")
        if submitted is not None and scan.started_at is not None:
            record["dispatch_ms"] = (scan.started_at-submitted)*1000
        if scan.finished_at is not None:
            record["result_poll_ms"] = (end-scan.finished_at)*1000
        if scan.result.error:
            self.ocr_errors += 1
        if self.verbose:
            report("worker_job", frame=scan.frame_id, **record, error=scan.result.error,
                   model_load_ms=scan.result.model_load_ms, predict_ms=scan.result.prediction_ms,
                   first_predict_ms=scan.result.first_prediction_ms, ocr_ms=scan.result.elapsed_ms,
                   crops=len(scan.result.input_sizes))

    def approved(self, begin, end, accepted, manager, scan):
        self.approvals += accepted
        self.rejections += not accepted
        if accepted and self.verbose:
            current = manager.output()
            m = current.metrics
            report("approval", frame=current.frame_id, capture_at=current.captured_at,
                   published_at=current.published_at, total_ms=m.total_ms, update_ms=m.update_ms,
                   detection_ms=m.detection_ms, mask_ms=m.mask_ms, preparation_ms=m.production_ms, mode=m.mode,
                   from_grab_ms=(current.published_at-m.times.capture_done)*1000 if m.times and m.times.capture_done else None)

    def painted(self, begin, end, result, share, event):
        if self.verbose and share.painted_at is not None and share.painted_at >= begin:
            report("paint", published_at=share._last_published_at, painted_at=share.painted_at,
                   approval_to_qt_ms=(share.painted_at-share._last_published_at)*1000)

    def resources(self):
        now = perf_counter()
        groups = defaultdict(lambda: [0.0, 0.0])
        try:
            threads = {t.id: t.user_time + t.system_time for t in self.process.threads()}
            for label, ident in (("capture_thread", self.capture_id), ("gui_thread", self.main_id)):
                groups[label][0] = threads.get(ident, 0)
            jobs = [self.process, *self.process.children(recursive=True)]
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            jobs = [self.process]
        for p in jobs:
            try:
                name = p.name().lower()
                role = ("app" if p == self.process else "browser" if name in ("chrome.exe", "msedge.exe")
                        else "ocr_worker" if "python" in name else "probe")
                t = p.cpu_times()
                groups[role][0] += t.user+t.system
                groups[role][1] += p.memory_info().rss/(1024*1024)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        result = {}
        for name, (cpu, rss) in groups.items():
            last, at = self.prior.get(name, (cpu, now))
            result[name] = {"cpu_pct_one_core": 100*(cpu-last)/(now-at) if now > at and cpu >= last else None,
                            "rss_mib": rss if name not in ("capture_thread", "gui_thread") else None}
            self.prior[name] = cpu, now
        self.last_resource = result
        self.resource_samples.append(result)
        return result

    def section(self, name, *, reset=False):
        times = self.capture_times.copy()
        gaps = np.diff(times)
        resource_stats = {}
        for role in {key for sample in self.resource_samples for key in sample}:
            resource_stats[role] = {field: stats([sample[role][field] for sample in self.resource_samples
                                                if role in sample and sample[role][field] is not None])
                                    for field in ("cpu_pct_one_core", "rss_mib")}
        report("summary", case=name, approvals=self.approvals, rejections=self.rejections,
               fps=stats(list(1/gaps)) if len(gaps) else None,
               capture_gap_ms=stats(list(gaps*1000)), stages={key: stats(rows) for key, rows in self.samples.items()},
               processes=resource_stats)
        if reset:
            self.capture_times.clear()
            self.samples.clear()
            self.resource_samples.clear()
            self.approvals = self.rejections = self.ocr_errors = 0

    def inspect_masks(self, scene, share, browser, size, output):
        raw = scene.pixels()
        boxes = [box for value in scene.gold for box in value.boxes]
        backdrop = np.asarray(scene.surface[::-1], dtype=np.int16)
        points = []
        for x, y, w, h in boxes:
            patch = raw[y:y+h, x:x+w].astype(np.int16)
            ys, xs = np.nonzero(np.max(np.abs(patch-backdrop), axis=2) >= 75)
            points.append(np.column_stack((x+xs, y+ys)).tolist())
        local = [sum(np.any(output.image[y, x]) for x, y in item) for item in points]
        qt = share.grab().toImage().convertToFormat(QImage.Format.Format_RGB888)
        h, w = qt.height(), qt.width()
        rgb = np.frombuffer(qt.bits(), np.uint8).reshape(h, qt.bytesPerLine())[:, :3*w].reshape(h, w, 3)
        red, green, blue = (rgb[:, :, i] for i in range(3))
        y0, x0 = np.nonzero((red > 220) & (green < 90) & (blue < 90))
        y1, x1 = np.nonzero((green > 215) & (red < 75) & (blue < 110))
        qt_nonblack = None
        if len(x0) and len(x1):
            sx = (x1.mean()-x0.mean())/(size[0]-20)
            sy = (y1.mean()-y0.mean())/(size[1]-20)
            qt_nonblack = [sum(np.any(rgb[round(y0.mean()+(y-9.5)*sy), round(x0.mean()+(x-9.5)*sx)])
                               for x, y in item) for item in points]
        black = np.all(output.image == 0, axis=2)
        _, _, components, _ = cv2.connectedComponentsWithStats(black.astype(np.uint8))
        mask_boxes = [(x, y, w, h) for x, y, w, h, area in components[1:].tolist() if w*h == area and min(w,h)>8]
        inner_boxes = [(x+3, y+3, w-6, h-6) for x, y, w, h in mask_boxes]
        inspect = f"inspectCapture({json.dumps(size)},{json.dumps([*boxes,*mask_boxes,*inner_boxes])},{json.dumps(points)})"
        detail = browser.call(inspect)
        report("mask_detail", scene=scene.name, local_nonblack=list(map(int, local)),
               qt_nonblack=None if qt_nonblack is None else list(map(int, qt_nonblack)),
               browser=detail, input_contrast_pixels=[len(item) for item in points],
               value_boxes=len(boxes), padded_boxes=len(mask_boxes))
        if self.cursor_only:
            pointer = QCursor.pos()
            target = QSize(*size).scaled(share.size(), Qt.AspectRatioMode.KeepAspectRatio)
            x, y, w, h = boxes[-1]
            hit = QPoint((share.width()-target.width())//2 + round((x+w/2)*target.width()/size[0]),
                         (share.height()-target.height())//2 + round((y+h/2)*target.height()/size[1]))
            try:
                QCursor.setPos(share.mapToGlobal(QPoint(35, 18)))
                stage8_desktop.wait_ms(260)
                report("cursor_outside_mask", browser=browser.call(inspect))
                QCursor.setPos(share.mapToGlobal(hit))
                stage8_desktop.wait_ms(260)
                report("cursor_on_mask", browser=browser.call(inspect))
                QCursor.setPos(share.mapToGlobal(hit+QPoint(5, 0)))
                stage8_desktop.wait_ms(120)
                report("cursor_moved_on_mask", browser=browser.call(inspect))
                QCursor.setPos(share.mapToGlobal(QPoint(35, 18)))
                stage8_desktop.wait_ms(260)
                report("cursor_left_mask", browser=browser.call(inspect))
            finally:
                QCursor.setPos(pointer)


def matrix(probe, stack, browsers):
    app = QApplication([])
    app.setQuitOnLastWindowClosed(False)
    scenes = list(motion("dev"))
    first, next_scene = scenes[:2]
    width, height = first.size
    fixture = Fixture()
    fixture.move(32, 65)
    dpi = app.primaryScreen().devicePixelRatio()
    fixture.resize(math.ceil(width/dpi), math.ceil(height/dpi))
    fixture.scene(first, first.size)
    fixture.show()
    stage8_desktop.wait_ms(250)
    x, y = client_origin(fixture)
    with MSS() as desktop:
        monitor = select_monitor(desktop, 1)
        times = defaultdict(list)
        for _ in range(8):
            begin = perf_counter()
            with MSS() as temporary:
                opened = perf_counter()
                old = temporary.monitors
                enumerated = perf_counter()
            closed = perf_counter()
            fresh = desktop._impl.monitors()  # Compare the pinned MSS backend without its public cache.
            assert old == fresh
            for label, elapsed in (("construction", opened-begin), ("enumeration", enumerated-opened),
                                   ("close", closed-enumerated), ("persistent_fresh", perf_counter()-closed)):
                times[label].append(elapsed*1000)
        report("source_candidate", **{label: stats(rows) for label, rows in times.items()})

        region = {"left": x, "top": y, "width": width, "height": height}
        start, meter, sampled = perf_counter(), FpsMeter(), perf_counter()
        while perf_counter()-start < 6:
            began = perf_counter()
            raw = capture_bgr(desktop, region)
            now = perf_counter()
            probe.samples["mss_ms"].append((now-began)*1000)
            if not np.array_equal(raw, fixture.expected):
                raise ScreenShotError("Sentetik alan eşleşmedi.")
            meter.measure(now)
            if now-sampled >= 1:
                sampled = now
                probe.resources()
            stage8_desktop.wait_ms(max(1, round((1/30-(perf_counter()-began))*1000)))
    probe.section("mss_only_fixture", reset=True)

    raw_capture = capture_session.capture_bgr

    def guarded(desktop, bounds):
        raw = raw_capture(desktop, bounds)
        if bounds != region or not np.array_equal(raw, fixture.expected):
            raise ScreenShotError("Sentetik alan eşleşmedi.")
        return raw

    stack.enter_context(patch("capture_session.capture_bgr", guarded))
    choice = SourceChoice(1, monitor.get("unique_id"), (x-monitor["left"], y-monitor["top"], width, height))
    session = CaptureSession(30, OcrConfig(), MaskPolicy(), RegionalConfig())
    stack.callback(session.join)
    stack.callback(session.shutdown)
    control = ControlWindow(session, [("Sentetik", choice)], 0)
    control.move(35, fixture.geometry().bottom()+50)
    stack.callback(control.close)
    control.start_capture()

    def safe(after=0):
        view = session.snapshot()
        output = view.output
        return output if output and output.published_at and output.published_at > after else None

    def interval(label, duration=5):
        probe.section("transition", reset=True)
        probe.resources()
        deadline = perf_counter()+duration
        while perf_counter() < deadline:
            stage8_desktop.wait_ms(1000)
            probe.resources()
        probe.section(label, reset=True)

    wait_for(safe, "matris ilk onayı", 55)
    interval("session_ocr_idle_no_control")
    control.show()
    control.open_share()
    interval("session_ocr_idle_qt")
    for exe in browsers:
        with ExitStack() as browser_stack:
            control.share.setWindowTitle(f"SSG Stage 9 Matrix {os.getpid()}")
            browser = Browser(browser_stack, exe, control.share.windowTitle(),
                              (monitor["width"]-625, monitor["height"]-475))
            assert browser.call("startCapture()")
            def surface():
                image = browser.call("inspectCapture([], [])")
                return image if image and image.get("surface") == "window" and image.get("markers") else None
            wait_for(surface, "matris tarayıcı görüntüsü")
            interval(f"{exe.stem}_idle")
            probe.section("transition", reset=True)
            probe.resources()
            before = safe().published_at
            fixture.scene(next_scene, first.size)
            wait_for(lambda: (view := session.snapshot()).output and view.output.state == FrameState.ANALYZING,
                     "matris OCR başlangıcı")
            while not safe(before):
                stage8_desktop.wait_ms(500)
                probe.resources()
                if perf_counter()-before > 45:
                    raise RuntimeError("Matris OCR onayı zaman aşımı.")
            probe.section(f"{exe.stem}_active", reset=True)
            before = safe().published_at
            fixture.scene(first, first.size)
            wait_for(lambda: safe(before), "matris sentetik kaynağı geri yükleme")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("browser", type=Path, nargs="+")
    parser.add_argument("--matrix", action="store_true")
    parser.add_argument("--legacy-wait", action="store_true")
    parser.add_argument("--cursor-only", action="store_true")
    parser.add_argument("--hold", type=float, default=5)
    args = parser.parse_args()
    with ExitStack() as stack:
        if not args.legacy_wait:
            stack.enter_context(patch("stage8_desktop.wait_ms", event_wait))
        probe = Probe(stack, cursor_only=args.cursor_only)
        try:
            if args.matrix:
                matrix(probe, stack, args.browser)
            else:
                run(args.browser[0], args.hold, profile=probe)
        finally:
            probe.section(args.browser[0].name)


if __name__ == "__main__":
    main()
