"""Measure native Windows capture and local Chromium window sharing with synthetic pixels only."""
from argparse import ArgumentParser
from contextlib import ExitStack
import ctypes
from ctypes import wintypes
from dataclasses import replace
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
import shutil
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter
from unittest.mock import patch

import numpy as np
from mss import MSS, ScreenShotError
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget

from benchmark import Resources
from capture import select_monitor
import capture_session
from capture_session import CaptureSession, SourceChoice
from config import OcrConfig
from gui import ControlWindow
from masking import MaskPolicy
from ocr_worker import OcrWorker
from regional import RegionalConfig, region_view
from robustness import motion
from safe_frame import FrameState
from sensitive_rules import Category

ROOT = Path(__file__).resolve().parent
wait_ms = QTest.qWait


class Fixture(QWidget):
    def __init__(self):
        super().__init__(None, Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.setWindowTitle("Sentetik SSG deney kaynağı")
        self.picture = QImage()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.GlobalColor.white)
        painter.drawImage(0, 0, self.picture)
        painter.end()

    def scene(self, scene, size):
        rgb = np.asarray(scene.image).copy()
        width, height = size
        rgb[2:18, 2:18] = (252, 21, 24)
        rgb[height-18:height-2, width-18:width-2] = (10, 235, 65)
        self.expected = rgb[:, :, ::-1].copy()
        base_width, base_height = scene.size
        self.picture = QImage(rgb.data, base_width, base_height, rgb.strides[0], QImage.Format.Format_RGB888).copy()
        self.picture.setDevicePixelRatio(self.devicePixelRatioF())
        self.repaint()


def client_origin(widget):
    point = wintypes.POINT()
    if not ctypes.windll.user32.ClientToScreen(wintypes.HWND(int(widget.winId())), ctypes.byref(point)):
        raise RuntimeError("Test penceresi kaynak konumu alınamadı.")
    return point.x, point.y


class Browser:
    def __init__(self, stack, exe, title, bounds):
        folder = Path(stack.enter_context(TemporaryDirectory(prefix="ssg-window-", ignore_cleanup_errors=True)))
        html = folder / "window_probe.html"
        shutil.copyfile(ROOT / "stage8_window_probe.html", html)
        profile = folder / "profile"
        self.diagnostics = folder / "browser.log"
        errors = stack.enter_context(self.diagnostics.open("w", encoding="utf-8"))
        position = f"--window-position={bounds[0]},{bounds[1]}"
        self.browser = subprocess.Popen([str(exe), f"--user-data-dir={profile}", "--remote-debugging-port=0",
                                         f"--auto-select-desktop-capture-source={title}",
                                         "--disable-background-networking", "--disable-sync", "--no-first-run",
                                         "--no-default-browser-check", "--enable-logging=stderr", position,
                                         "--window-size=580,450", html.as_uri()], stdout=subprocess.DEVNULL, stderr=errors)
        stack.callback(self.close, self.browser)
        self.bridge = subprocess.Popen(["node.exe", str(ROOT / "stage8_browser.mjs"), str(profile)],
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
        stack.callback(self.close, self.bridge)
        self.responses = Queue()
        Thread(target=self.read_responses, daemon=True).start()
        if not self.reply(20).get("ready"):
            raise RuntimeError("Yerel tarayıcı CDP oturumu açılmadı.")

    @staticmethod
    def close(process):
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=5)

    def read_responses(self):
        for line in self.bridge.stdout:
            self.responses.put([json.loads(line)])

    def reply(self, seconds=10):
        def read():
            try:
                return self.responses.get_nowait()
            except Empty:
                if self.bridge.poll() is not None:
                    raise RuntimeError("Yerel tarayıcı bağlantısı kapandı.")
        result, = wait_for(read, "tarayıcı yanıtı", seconds)
        if isinstance(result, dict) and "bridge_error" in result:
            raise RuntimeError(f"{result['bridge_error']}; browser exit {self.browser.poll()}; "
                               f"{self.diagnostics.read_text(encoding='utf-8', errors='replace')[-1800:]}")
        return result

    def call(self, expression):
        self.bridge.stdin.write(json.dumps(expression) + "\n")
        self.bridge.stdin.flush()
        return self.reply()


def wait_for(predicate, name, seconds=25):
    start = perf_counter()
    while perf_counter() - start < seconds:
        result = predicate()
        if result:
            return result
        wait_ms(40)
    raise RuntimeError(f"Deney zaman aşımı {name}")


def masks(image, scene):
    black = np.all(image == 0, axis=2)
    counts = dict(full=0, partial=0, uncovered=0)
    for value in scene.gold:
        patches = [region_view(black, box) for box in value.boxes]
        key = "full" if all(np.all(patch) for patch in patches) else "partial" if any(np.any(patch) for patch in patches) else "uncovered"
        counts[key] += 1
    return counts


def run(exe, hold, *, profile=None):
    app = QApplication([])
    app.setQuitOnLastWindowClosed(False)
    scenes = {scene.name[4:]: scene for scene in motion("dev")}
    size = scenes["initial"].size
    smaller = (size[0]-20, size[1]-20)
    with MSS() as desktop:
        monitor = select_monitor(desktop, 1)
    fixture = Fixture()
    fixture.move(32, 65)
    dpr = app.primaryScreen().devicePixelRatio()
    fixture.resize(math.ceil(size[0]/dpr), math.ceil(size[1]/dpr))
    fixture.scene(scenes["initial"], size)
    fixture.show()
    wait_ms(200)
    source_x, source_y = client_origin(fixture)
    left, top = source_x-monitor["left"], source_y-monitor["top"]
    actual_capture = capture_session.capture_bgr
    submitted, rejected_pixels = [], 0
    inject_error = False
    submit = OcrWorker.submit
    poll = OcrWorker.poll

    def protected_capture(desktop, region):
        nonlocal rejected_pixels
        raw = actual_capture(desktop, region)
        width, height = region["width"], region["height"]
        expected = fixture.expected[:height, :width]
        if (region["left"], region["top"]) != (source_x, source_y) or not np.array_equal(raw, expected):
            rejected_pixels += 1
            raise ScreenShotError("Pikseller sentetik kaynağın izin verilen alanıyla eşleşmedi.")
        return raw

    def count_submit(worker, ident, captured, image, regions=None, *, prepared=False):
        ok = submit(worker, ident, captured, image, regions, prepared=prepared)
        if ok:
            submitted.append((perf_counter(), ident, 1 if regions is None else len(regions), regions is not None))
        return ok

    def fail_one_reply(worker, ident, captured):
        nonlocal inject_error
        scan = poll(worker, ident, captured)
        if scan is not None and inject_error:
            inject_error = False
            return replace(scan, result=replace(scan.result, error="prediction"))
        return scan

    def report(step, **record):
        print(json.dumps({"step": step, **record}, ensure_ascii=True), flush=True)

    with ExitStack() as stack:
        stack.enter_context(patch("capture_session.capture_bgr", protected_capture))
        stack.enter_context(patch.object(OcrWorker, "submit", count_submit))
        stack.enter_context(patch.object(OcrWorker, "poll", fail_one_reply))
        source_a = SourceChoice(1, monitor.get("unique_id"), (left, top, *size))
        source_b = SourceChoice(1, monitor.get("unique_id"), (left, top, *smaller))
        session = CaptureSession(30, OcrConfig(), MaskPolicy(), RegionalConfig())
        stack.callback(session.join)
        stack.callback(session.shutdown)
        control = ControlWindow(session, [("Sentetik alan", source_a), ("Dar sentetik alan", source_b)], 0)
        control.move(35, fixture.geometry().bottom()+50)
        control.show()
        stack.callback(control.close)
        share = control.share
        share.setWindowTitle(f"SSG Synthetic Output Stage 8 {os.getpid()}")
        control.open_share()
        safe_position = share.pos()
        wait_ms(350)
        if profile is not None:
            profile.app_ready()
        report("environment", monitor=[monitor["width"], monitor["height"]], dpr=dpr, capture_size=size, browser=exe.name)
        browser = Browser(stack, exe, share.windowTitle(), (monitor["width"]-625, monitor["height"]-475))

        def probe(scene=None, dimensions=size, *, output=None, clear_boxes=(), seconds=10, required=True,
                  video_size=None):
            boxes = [box for value in scene.gold for box in value.boxes] if scene else []
            verify = range(len(boxes)) if output is None else [
                index for index, box in enumerate(boxes) if not np.any(region_view(output.image, box))
            ]
            expression = f"inspectCapture({json.dumps(dimensions)}, {json.dumps([*boxes, *clear_boxes])})"
            last = None

            def good():
                nonlocal last
                last = browser.call(expression)
                if not last or last.get("surface") != "window":
                    return None
                if video_size is not None and last.get("dimensions") != list(video_size):
                    return None
                if scene is None:
                    return last if last.get("center_black", 0) > .98 else None
                fractions = last.get("mask_fractions", [])
                if (len(fractions) == len(boxes) + len(clear_boxes)
                        and all(fractions[index] > .97 for index in verify)
                        and all(fraction < .03 for fraction in fractions[len(boxes):])):
                    return last
                return None

            try:
                return {**wait_for(good, "tarayıcı video pikselleri", seconds), "verified": True}
            except RuntimeError:
                if not required:
                    return {**(last or {}), "verified": False}
                report("browser_probe_error", last=last)
                raise

        def approved(scene, mark, job_count, phase_resources, dimensions=size, *, clear_boxes=()):
            def current():
                if profile is None:
                    phase_resources.sample()
                view = session.snapshot()
                output = view.output
                painted = share.painted_at
                times = output.metrics.times if output and output.metrics else None
                if (output and times and times.capture_done is not None and times.capture_done >= mark
                        and painted is not None and painted >= output.published_at):
                    return view

            view = wait_for(current, f"{scene.name} onayı", 45)
            output = view.output
            painted_at = share.painted_at
            in_window = masks(output.image, scene)
            counters = [job for job in submitted[job_count:] if job[1] <= output.frame_id]
            video = probe(scene, dimensions, output=output, clear_boxes=clear_boxes)
            if profile is not None:
                video["observed_after_qt_ms"] = (perf_counter()-painted_at)*1000
                profile.resources()
                if scene.name in ("dev-initial", "dev-tab"):
                    profile.inspect_masks(scene, share, browser, dimensions, output)
            report(scene.name, fps=view.capture_fps, jobs=len(counters), model_calls=sum(job[2] for job in counters),
                   regional=sum(job[3] for job in counters), event_to_approval_ms=(output.published_at-mark)*1000,
                   capture_to_approval_ms=output.metrics.total_ms,
                   approval_to_paint_ms=(painted_at-output.published_at)*1000,
                   capture_to_paint_ms=(painted_at-output.captured_at)*1000,
                   update_interval_ms=output.metrics.update_ms, **in_window, video=video, **phase_resources.result())
            return output

        def fullscreen(scene, output):
            start = perf_counter()
            share.raise_()
            share.activateWindow()
            handle = wintypes.HWND(int(share.winId()))
            # The test puts the target above its own browser window without changing its HWND.
            user = ctypes.windll.user32
            flags = 0x0013  # SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE
            user.SetWindowPos(handle, wintypes.HWND(-1), 0, 0, 0, 0, flags)
            try:
                QTest.keyClick(share, Qt.Key.Key_F11)
                share.raise_()
                wait_for(lambda: session.snapshot().status == "blocked", "tam ekranda çakışma")
                assert share.isFullScreen() and session.snapshot().output.frame_id == output.frame_id
                report("fullscreen", pause_ms=(perf_counter()-start)*1000,
                       video=probe(scene, required=False, seconds=6,
                                   video_size=(monitor["width"], monitor["height"])))
            finally:
                QTest.keyClick(share, Qt.Key.Key_Escape)
                user.SetWindowPos(handle, wintypes.HWND(-2), 0, 0, 0, 0, flags)
            assert not share.isFullScreen()
            share.move(safe_position)
            wait_for(lambda: session.snapshot().status == "running", "tam ekrandan dönüş")

        assert browser.call("startCapture()")
        report("initial_black", video=probe())
        mark, job_count = perf_counter(), len(submitted)
        phase_resources = Resources()
        control.start_capture()
        current_scene = scenes["initial"]
        current = approved(current_scene, mark, job_count, phase_resources)
        if profile is not None and profile.cursor_only:
            fullscreen(current_scene, current)
            control.close()
            wait_for(lambda: not session.is_alive() and not share.isVisible(), "uygulama kapanışı")
            report("shutdown", rejected_nonsynthetic_reads=rejected_pixels,
                   track=browser.call("inspectCapture([], [])").get("state"))
            return
        resources = Resources()
        for name in ("type", "scroll-y", "tab", "move", "open", "clear"):
            mark, job_count = perf_counter(), len(submitted)
            phase_resources = Resources()
            fixture.scene(scenes[name], size)
            active = wait_for(lambda: (view.output if (view := session.snapshot()).output and
                            view.output.state == FrameState.ANALYZING else None), "bekleyen OCR")
            assert active.frame_id == current.frame_id and active.image is current.image
            if name == "scroll-y":
                report("pending_video", video=probe(current_scene, output=current))
            cleared = [box for value in current_scene.gold if value.category == Category.API_KEY
                       for box in value.boxes] if name == "clear" else []
            current_scene = scenes[name]
            current = approved(current_scene, mark, job_count, phase_resources, clear_boxes=cleared)
            resources.sample()

        share.resize(710, 530)
        wait_ms(350)
        report("resize_share", video=probe(scenes["clear"]))
        fullscreen(scenes["clear"], current)

        share.move(fixture.pos())
        wait_for(lambda: session.snapshot().status == "blocked", "pencere çakışması")
        start, old_jobs = perf_counter(), len(submitted)
        wait_ms(1500)
        assert session.snapshot().output.frame_id == current.frame_id and len(submitted) == old_jobs
        report("overlap", hold_ms=(perf_counter()-start)*1000, status=control.status.text(),
               rate=control.update_rate.text(), video=probe(scenes["clear"], required=False, seconds=4))
        share.move(safe_position)
        wait_for(lambda: session.snapshot().status == "running", "çakışma bitişi")

        share.close()
        wait_ms(260)
        assert not share.isVisible()
        ended = browser.call("inspectCapture([], [])")
        control.open_share()
        wait_ms(260)
        assert browser.call("startCapture()")
        report("reopen", closed_track=ended.get("state"), video=probe(scenes["clear"]))

        inject_error = True
        fixture.scene(scenes["suffix"], size)
        failure = wait_for(lambda: (view.output if (view := session.snapshot()).output and
                           view.output.state == FrameState.FAILED and view.output.failure == "OCR" else None), "OCR hatası")
        assert failure.image is current.image and failure.frame_id == current.frame_id
        report("ocr_error", video=probe(scenes["clear"]))

        fixture.scene(scenes["initial"], smaller)
        mark, job_count = perf_counter(), len(submitted)
        phase_resources = Resources()
        control.source.setCurrentIndex(1)
        assert control.running
        report("source_resolution_black", video=probe(dimensions=smaller))
        current = approved(scenes["initial"], mark, job_count, phase_resources, smaller)

        if profile is not None and hasattr(control, "ocr_mode"):
            for mode_index in (1, 0):
                mark, job_count = perf_counter(), len(submitted)
                phase_resources = Resources()
                control.ocr_mode.setCurrentIndex(mode_index)
                report("mode_black", regional=mode_index == 0, video=probe(dimensions=smaller))
                current = approved(scenes["initial"], mark, job_count, phase_resources, smaller)
                assert current.metrics.mode == "full"

        start, old_jobs = perf_counter(), len(submitted)
        steady_resources = Resources()
        sampled_at = start
        observed = {current.frame_id}
        while perf_counter()-start < hold:
            view = session.snapshot()
            if view.output and view.output.frame_id is not None:
                observed.add(view.output.frame_id)
            if profile is None:
                steady_resources.sample()
                resources.sample()
            if profile is not None and perf_counter()-sampled_at >= 10:
                sampled_at = perf_counter()
                view = session.snapshot()
                if view.output and view.output.frame_id is not None:
                    coverage = masks(view.output.image, scenes["initial"])
                    assert coverage["partial"] == coverage["uncovered"] == 0
                report("endurance_sample", seconds=sampled_at-start, approvals=len(observed)-1,
                       jobs=len(submitted)-old_jobs, fps=view.capture_fps, status=view.status,
                       resources=profile.resources())
            wait_ms(220)
        view = session.snapshot()
        last = view.output
        report("unchanged", seconds=perf_counter()-start, approvals=len(observed)-1,
               jobs=len(submitted)-old_jobs, fps=view.capture_fps,
               capture_to_approval_ms=last.metrics.total_ms, update_interval_ms=last.metrics.update_ms,
               video=probe(scenes["initial"], smaller), **steady_resources.result())
        report("resources", **resources.result())
        if profile is not None:
            fixture.scene(scenes["suffix"], smaller)
            wait_for(lambda: (view := session.snapshot()).output and view.output.state == FrameState.ANALYZING,
                     "işlem sürerken kapatma")
            closing_at = perf_counter()
        control.close()
        wait_for(lambda: not session.is_alive() and not share.isVisible(), "uygulama kapanışı")
        report("shutdown", rejected_nonsynthetic_reads=rejected_pixels,
               track=browser.call("inspectCapture([], [])").get("state"),
               active_close_ms=(perf_counter()-closing_at)*1000 if profile is not None else None)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("browser", type=Path)
    parser.add_argument("--hold", type=float, default=36)
    args = parser.parse_args()
    run(args.browser, args.hold)
