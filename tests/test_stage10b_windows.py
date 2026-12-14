"""Opt-in native Qt and screen capture verification using only synthetic pixels."""
import ctypes
from ctypes.wintypes import HWND, POINT, UINT
import math
import os
import sys
from time import monotonic

import numpy as np
from mss import MSS
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication
import pytest

from capture import select_monitor
from capture_session import CaptureSession, SourceChoice
from config import OcrConfig
from gui import ControlWindow
from masking import MaskPolicy
from ocr_worker import OcrWorker
from regional import RegionalConfig, region_view
from robustness import typography
from stage8_desktop import Fixture, client_origin


def wait_for(check, *, seconds=100):
    deadline = monotonic() + seconds
    loop = QEventLoop()
    while monotonic() < deadline:
        result = check()
        if result:
            return result
        QTimer.singleShot(25, loop.quit)
        loop.exec()
    pytest.fail("Windows doğrulaması beklenen duruma ulaşmadı")


def covers(widget, x, y, w, h):
    user = ctypes.windll.user32
    user.WindowFromPoint.argtypes, user.WindowFromPoint.restype = [POINT], HWND
    user.GetAncestor.argtypes, user.GetAncestor.restype = [HWND, UINT], HWND
    handle = int(widget.winId())
    return all(user.GetAncestor(user.WindowFromPoint(POINT(x + a, y + b)), 2) == handle
               for a, b in ((5, 5), (w - 5, 5), (5, h - 5), (w - 5, h - 5), (w//2, h//2)))


@pytest.mark.parametrize("backend,device", [("mss", "gpu"), ("dxcam", "cpu"), ("dxcam", "gpu")])
def test_native_window_only_shows_approved_synthetic_masks(backend, device, monkeypatch):
    if sys.platform != "win32" or os.environ.get("SSG_TEST_WINDOWS") not in (f"{backend}-{device}", "all"):
        pytest.skip("SSG_TEST_WINDOWS ile fiziksel Windows oturumunda kombinasyonu seçin")
    app = QApplication.instance() or QApplication([])
    assert app.platformName() == "windows"
    with MSS() as desktop:
        monitor = select_monitor(desktop, None)
        number = desktop.monitors.index(monitor)
    scene = next(scene for scene in typography("eval") if scene.name == "eval-font-12")
    width, height = scene.size
    fixture = Fixture()
    fixture.move(32, 65)
    dpr = app.primaryScreen().devicePixelRatio()
    fixture.resize(math.ceil(width/dpr), math.ceil(height/dpr))
    expected = None

    def draw(item):
        nonlocal expected
        image = item.pixels()
        picture = QImage(image.data, width, height, image.strides[0], QImage.Format.Format_BGR888).copy()
        picture.setDevicePixelRatio(fixture.devicePixelRatioF())
        fixture.picture = picture
        expected = image
        fixture.repaint()

    def assert_masked(output, item):
        for value in item.gold:
            assert all(not np.any(region_view(output.image, box)) for box in value.boxes), (item.name, value.category)

    draw(scene)
    fixture.show()
    app.processEvents()
    x, y = client_origin(fixture)
    wait_for(lambda: covers(fixture, x, y, width, height), seconds=4)

    def verify(frame):
        if frame is None:
            return None
        h, w = frame.shape[:2]
        reference = expected[:h, :w]
        if not covers(fixture, x, y, w, h):
            return None
        if backend == "mss":
            return frame if np.array_equal(frame, reference) else None
        # DXGI can apply a different color transfer. Check the layout of the known fixture.
        sample = frame[::4, ::4, 1].ravel()
        expected_sample = reference[::4, ::4, 1].ravel()
        return frame if sample.std() > 5 and np.corrcoef(sample, expected_sample)[0, 1] > 0.9 else None

    import capture_session
    capture_errors = []
    if backend == "mss":
        grab = capture_session.capture_bgr
        monkeypatch.setattr(capture_session, "capture_bgr", lambda desktop, region: verify(grab(desktop, region)))
    else:
        open_camera = capture_session.DxcamCapture.__init__
        grab = capture_session.DxcamCapture.grab

        def trace(operation, *args):
            try:
                return operation(*args)
            except Exception as failure:
                capture_errors.append(f"{type(failure).__name__}: {failure}")
                raise

        monkeypatch.setattr(capture_session.DxcamCapture, "__init__", lambda *args: trace(open_camera, *args))
        monkeypatch.setattr(capture_session.DxcamCapture, "grab", lambda camera: trace(lambda: verify(grab(camera))))

    gpu_processes = {}
    submit = OcrWorker.submit

    def track_worker(worker, *args, **kwargs):
        accepted = submit(worker, *args, **kwargs)
        if accepted and worker.device == "gpu" and worker.context and worker.context.process:
            process = worker.context.process
            gpu_processes[process.pid] = process
        return accepted

    monkeypatch.setattr(OcrWorker, "submit", track_worker)

    left, top = x - monitor["left"], y - monitor["top"]
    key = monitor.get("unique_id")
    choice = SourceChoice(number, key, (left, top, width, height))
    narrower = SourceChoice(number, key, (left, top, width - 20, height))
    session = CaptureSession(30, OcrConfig(), MaskPolicy(), RegionalConfig())
    control = ControlWindow(session, [("Sentetik alan", choice), ("Dar sentetik alan", narrower)], 0)
    control.move(32, math.ceil((y + height)/dpr) + 50)
    try:
        control.show()
        control.open_share()
        if backend == "dxcam":
            control.capture_backend.setCurrentIndex(1)
        if device == "gpu":
            control.ocr_engine.setCurrentIndex(1)
        assert control.share.grab().toImage().pixelColor(40, 40).name() == "#000000"
        control.start_capture()
        if device == "gpu":
            wait_for(lambda: session.snapshot().status == "preparing")
            assert session.snapshot().output is None
            control.refresh()
            assert "hazırlanıyor" in control.active_ocr.text()

        def approved():
            view = session.snapshot()
            if view.output and view.output.frame_id is not None:
                return view
            assert not view.ocr_fallback
            assert not view.capture_fallback, capture_errors
            return None

        first = wait_for(approved)
        assert first.ocr_device == device and not first.ocr_fallback
        if backend == "dxcam":
            assert first.capture_backend == backend and not first.capture_fallback
        assert_masked(first.output, scene)
        wait_for(lambda: control.share.painted_at is not None)
        next_scene = next(item for item in typography("eval") if item.name == "eval-font-14")
        draw(next_scene)
        control.source.setCurrentIndex(1)
        assert control.share.grab().toImage().pixelColor(40, 40).name() == "#000000"
        assert session.snapshot().output is None or session.snapshot().output.frame_id is None
        second = wait_for(approved)
        assert second.output.frame_id != first.output.frame_id and second.ocr_device == device
        assert second.output.image.shape[:2] == (height, width - 20)
        assert_masked(second.output, next_scene)
        if device == "gpu":
            assert len(gpu_processes) == 1

        if (backend, device) == ("mss", "gpu"):
            process, = gpu_processes.values()
            process.terminate()
            process.join(8)
            assert not process.is_alive()
            draw(scene)
            fallback = wait_for(lambda: view if (view := session.snapshot()).ocr_fallback else None)
            assert fallback.ocr_device == "cpu" and fallback.output.image is second.output.image
            recovered = wait_for(lambda: view if (view := session.snapshot()).output and
                                 view.output.frame_id not in (None, second.output.frame_id) else None)
            assert recovered.ocr_device == "cpu"
            assert_masked(recovered.output, scene)
            assert len(gpu_processes) == 1
    finally:
        session.shutdown()
        session.join()
        control.close()
        fixture.close()


def test_native_close_interrupts_gpu_preparation(monkeypatch):
    if sys.platform != "win32" or os.environ.get("SSG_TEST_WINDOWS") != "gpu-close":
        pytest.skip("SSG_TEST_WINDOWS=gpu-close ile gerçek süreç kapanışı sınanır")
    app = QApplication.instance() or QApplication([])
    assert app.platformName() == "windows"
    from capture_session import CaptureSession
    import capture_session

    def forbidden(*_):
        pytest.fail("GPU hazırlığı sırasında ekran yakalanmamalı")

    monkeypatch.setattr(capture_session, "capture_bgr", forbidden)
    process = []
    dispatch = OcrWorker._dispatch

    def record(worker, operation, *args):
        dispatch(worker, operation, *args)
        if worker.context and worker.context.process:
            process.append(worker.context.process)

    monkeypatch.setattr(OcrWorker, "_dispatch", record)
    session = CaptureSession(30, OcrConfig(device="gpu"), MaskPolicy())
    control = ControlWindow(session, [("Sentetik hazırlık", SourceChoice(1, None))], 0)
    try:
        control.start_capture()
        wait_for(lambda: process and session.snapshot().status == "preparing", seconds=15)
        assert session.snapshot().output is None
        control.close()
        wait_for(lambda: not session.is_alive(), seconds=10)
        assert len(process) == 1 and not process[0].is_alive()
    finally:
        session.shutdown()
        session.join()
        control.close()
