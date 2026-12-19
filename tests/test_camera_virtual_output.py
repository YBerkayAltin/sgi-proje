"""Qt offscreen + fake-sink regression tests for optional Phase 4 virtual camera output.

Safety & test boundaries:
- Zero physical webcam, active desktop window, real pyvirtualcam/OBS install/launch, or network I/O.
- Normal webcam preview and virtual camera output are verified purely with synthetic/mock sources
  and an injected fake virtual camera sink.
- Does NOT claim real Meet/Zoom/OBS verification.
"""
from __future__ import annotations

from dataclasses import replace
from enum import Enum
import os
import sys
from threading import Event, Lock, Thread
from time import perf_counter, sleep
from types import ModuleType

import numpy as np
import pytest
from PySide6.QtGui import QColor, QImage
from PySide6.QtCore import QProcess
from PySide6.QtWidgets import QApplication, QMessageBox

from camera_candidates import YoloInstancePersonTracker, YoloInstanceTrackerConfig
import camera_preview_window
from camera_preview_window import CameraControlTab
from camera_privacy import CameraFrameState
from camera_session import (
    CAMERA_PREVIEW_SIZE,
    CameraDisplayFrame,
    CameraPrivacyWorker,
    render_safe_silhouette,
)
from camera_virtual_output import (
    CameraVirtualOutput,
    PyVirtualCamSink,
    VirtualCameraUnavailableError,
)
from capture_session import SourceChoice
from gui import ControlWindow
from tests.test_camera_preview import (
    BG_BGR,
    BYSTANDER_BGR,
    BYSTANDER_FAR,
    BYSTANDER_OVERLAP,
    FACE_BGR,
    PHONE_BGR,
    PHONE_ON_SPEAKER,
    SIZE,
    SPEAKER_BGR,
    SPEAKER_BOX,
    FakeScreenSession,
    HeadlessMockCameraSource,
    ScriptedCameraDetector,
    _detect_synthetic,
    _pixel,
    _synthetic_scene,
    _wait_until,
)


def test_camera_setup_installs_only_on_request_without_starting_camera(qt, monkeypatch):
    class ChooseInstall(QMessageBox):
        def exec(self):
            pass

        def clickedButton(self):
            return next(button for button in self.buttons() if button.text() == "Paketi kur")

    calls = []
    src = HeadlessMockCameraSource()
    tab = CameraControlTab(worker=CameraPrivacyWorker(source_factory=lambda *_: src))
    monkeypatch.setattr(camera_preview_window, "find_spec", lambda _: None)
    monkeypatch.setattr(camera_preview_window, "QMessageBox", ChooseInstall)
    monkeypatch.setattr(tab._installer, "start", lambda *args: calls.append(args))
    try:
        assert not calls
        tab._show_virtual_camera_setup()
        assert len(calls) == 1
        assert calls[0][1] == ["-m", "pip", "install", "pyvirtualcam"]
        tab._virtual_camera_install_finished(0, QProcess.ExitStatus.NormalExit)
        assert "Paket hazır" in tab.virtual_camera_status.text()
        assert not tab.virtual_camera_toggle.isChecked()
        assert src.open_count == 0
    finally:
        tab.shutdown()


@pytest.fixture(scope="module")
def qt():
    previous = os.environ.get("QT_QPA_PLATFORM")
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    application = QApplication.instance() or QApplication([])
    yield application
    if previous is None:
        del os.environ["QT_QPA_PLATFORM"]
    else:
        os.environ["QT_QPA_PLATFORM"] = previous


class FakeVirtualCameraSink:
    """Thread-safe fake virtual camera sink recording every frame, lifecycle event, and concurrency check."""

    def __init__(
        self,
        *,
        device: str = "Fake Virtual Camera",
        backend: str = "fake",
        fail_open: Exception | None = None,
        fail_send_on: set[int] | None = None,
        fail_send_exc: Exception | None = None,
        fail_close: Exception | None = None,
        block_on_send_call: int | None = None,
    ) -> None:
        self._device = device
        self._backend = backend
        self.fail_open = fail_open
        self.fail_send_on = set(fail_send_on or ())
        self.fail_send_exc = fail_send_exc or RuntimeError("fake_driver_send_failed")
        self.fail_close = fail_close
        self.block_on_send_call = block_on_send_call

        self._lock = Lock()
        self.open_count = 0
        self.close_count = 0
        self.is_open = False
        self.frames: list[np.ndarray] = []
        self.frame_writeable_flags: list[bool] = []
        self.frame_contiguous_flags: list[bool] = []
        self.send_after_close_count = 0
        self.concurrent_io_violations = 0
        self._in_io = False
        self.send_entered = Event()
        self.release_send = Event()

    @property
    def device(self) -> str | None:
        return self._device if self.is_open else None

    @property
    def backend(self) -> str | None:
        return self._backend if self.is_open else None

    def open(self) -> None:
        with self._lock:
            self.open_count += 1
            if self.fail_open is not None:
                raise self.fail_open
            self.is_open = True

    def send(self, frame: np.ndarray) -> None:
        with self._lock:
            if self._in_io:
                self.concurrent_io_violations += 1
            self._in_io = True
            if not self.is_open:
                self.send_after_close_count += 1
                self._in_io = False
                raise RuntimeError("send_after_close")
            call_idx = len(self.frames) + 1
            should_block = self.block_on_send_call == call_idx
            should_fail = call_idx in self.fail_send_on
            frame_copy = frame.copy()
            writeable = bool(frame.flags.writeable)
            contiguous = bool(frame.flags.c_contiguous)

        try:
            if should_block:
                self.send_entered.set()
                self.release_send.wait(timeout=3.0)
            if should_fail:
                raise self.fail_send_exc
            with self._lock:
                self.frames.append(frame_copy)
                self.frame_writeable_flags.append(writeable)
                self.frame_contiguous_flags.append(contiguous)
        finally:
            with self._lock:
                self._in_io = False

    def close(self) -> None:
        with self._lock:
            if self._in_io:
                self.concurrent_io_violations += 1
            self._in_io = True
            self.close_count += 1
            self.is_open = False
        try:
            if self.fail_close is not None:
                raise self.fail_close
        finally:
            with self._lock:
                self._in_io = False


def _make_sealed_masked_frame(
    *,
    generation: int = 2,
    frame_id: int = 1,
    captured_at: float = 10.0,
    published_at: float = 10.01,
    marker_color: tuple[int, int, int] = SPEAKER_BGR,
    size: tuple[int, int] = SIZE,
    opaque: bool = False,
    state: CameraFrameState = CameraFrameState.PROTECTED,
    reason: str = "ok",
    is_silhouette: bool = False,
    writable: bool = False,
    non_contiguous: bool = False,
) -> CameraDisplayFrame:
    w, h = size
    img = np.zeros((h, w, 3), dtype=np.uint8)
    if not opaque:
        sx, sy, sw, sh = SPEAKER_BOX
        if sy + sh <= h and sx + sw <= w:
            img[sy:sy + sh, sx:sx + sw] = marker_color
        else:
            img[:, :] = marker_color
    if non_contiguous:
        # Slice every other column from double-width array -> non-C-contiguous (h, w, 3).
        wide = np.zeros((h, w * 2, 3), dtype=np.uint8)
        wide[:, ::2, :] = img
        img = wide[:, ::2, :]
        assert not img.flags.c_contiguous
    if not writable:
        img.setflags(write=False)
    return CameraDisplayFrame(
        image=img,
        state=state,
        generation=generation,
        frame_id=frame_id,
        captured_at=captured_at,
        published_at=published_at,
        opaque=opaque,
        reason=reason,
        is_silhouette=is_silhouette,
    )


def _is_all_black(frame: np.ndarray) -> bool:
    return bool(frame.dtype == np.uint8 and frame.shape == (SIZE[1], SIZE[0], 3) and np.all(frame == 0))


# ---------------------------------------------------------------------------
# 1. Lazy optional dependency, default OFF, and PyVirtualCamSink API contract
# ---------------------------------------------------------------------------


def test_default_off_lazy_dependency_never_imports_pyvirtualcam_or_opens_driver():
    assert "pyvirtualcam" not in sys.modules
    opened = 0

    def factory(size, fps):
        nonlocal opened
        opened += 1
        return FakeVirtualCameraSink()

    output = CameraVirtualOutput(sink_factory=factory)
    snap = output.snapshot()
    assert snap.enabled is False
    assert snap.status == "stopped"
    assert snap.showing_black is True
    assert opened == 0
    assert "pyvirtualcam" not in sys.modules


def test_missing_pyvirtualcam_package_surfaces_clear_error_and_stays_off(monkeypatch):
    # Ensure pyvirtualcam import fails even if some host ever had it installed.
    monkeypatch.setitem(sys.modules, "pyvirtualcam", None)
    output = CameraVirtualOutput()
    view = output.start()
    assert view.enabled is False
    assert view.status == "error"
    assert view.reason == "driver_unavailable"
    assert view.last_error is not None
    assert "pyvirtualcam" in view.last_error
    assert "Normal önizleme" in view.last_error


def test_pyvirtualcam_sink_uses_verified_bgr_api_and_maps_driver_open_error(monkeypatch):
    created: list[dict] = []

    class FakePixelFormat(Enum):
        RGB = "rgb"
        BGR = "bgr"

    class FakeCam:
        def __init__(self, width, height, fps, *, fmt, device=None, backend=None):
            created.append(
                {
                    "width": width,
                    "height": height,
                    "fps": fps,
                    "fmt": fmt,
                    "device": device,
                    "backend": backend,
                }
            )
            self.device = device or "OBS Virtual Camera"
            self.backend = backend or "obs"
            self.sent: list[np.ndarray] = []
            self.closed = False

        def send(self, frame):
            assert frame.dtype == np.uint8
            assert frame.flags.c_contiguous
            self.sent.append(frame.copy())

        def close(self):
            self.closed = True

    fake_mod = ModuleType("pyvirtualcam")
    fake_mod.PixelFormat = FakePixelFormat
    fake_mod.Camera = FakeCam
    monkeypatch.setitem(sys.modules, "pyvirtualcam", fake_mod)

    sink = PyVirtualCamSink(SIZE, 30)
    sink.open()
    assert sink.device == "OBS Virtual Camera"
    assert sink.backend == "obs"
    assert created == [
        {
            "width": SIZE[0],
            "height": SIZE[1],
            "fps": 30.0,
            "fmt": FakePixelFormat.BGR,
            "device": None,
            "backend": None,
        }
    ]
    black = np.zeros((SIZE[1], SIZE[0], 3), dtype=np.uint8)
    black.setflags(write=False)
    sink.send(black)
    assert len(sink._cam.sent) == 1
    sink.close()
    assert sink.device is None

    # Driver missing / RuntimeError from pyvirtualcam.Camera -> clear VirtualCameraUnavailableError.
    class MissingDriverCam:
        def __init__(self, **_kwargs):
            raise RuntimeError("No virtual camera backend available")

    fake_mod.Camera = MissingDriverCam
    failing_sink = PyVirtualCamSink(SIZE, 30)
    with pytest.raises(VirtualCameraUnavailableError, match="OBS Virtual Camera"):
        failing_sink.open()


# ---------------------------------------------------------------------------
# 2. Initial black, strict provenance/buffer checks, and monotonic TTL
# ---------------------------------------------------------------------------


def test_initial_open_is_black_and_rejects_raw_silhouette_writable_noncontiguous_and_preopen():
    now = [10.0]
    sink = FakeVirtualCameraSink()
    output = CameraVirtualOutput(sink_factory=lambda *_: sink, clock=lambda: now[0], frame_ttl_s=0.50)

    view = output.start(min_generation=2)
    assert view.enabled is True
    assert view.showing_black is True
    assert view.reason == "initial_black"
    assert view.black_frames_sent == 1
    assert view.protected_frames_sent == 0
    assert len(sink.frames) == 1
    assert _is_all_black(sink.frames[0])
    assert sink.frame_writeable_flags[0] is False
    assert sink.frame_contiguous_flags[0] is True

    # Raw numpy array & QImage -> TypeError!
    with pytest.raises(TypeError):
        output.submit(_synthetic_scene(speaker=True))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        output.submit(QImage(10, 10, QImage.Format.Format_BGR888))  # type: ignore[arg-type]

    # Pre-open frame (published_at < opened_at=10.0) -> rejected, stays black!
    pre_open = _make_sealed_masked_frame(generation=2, frame_id=1, captured_at=9.90, published_at=9.95)
    assert output.submit(pre_open) is False
    assert len(sink.frames) == 1

    # Valid fresh sealed contiguous masked frame -> SENT!
    now[0] = 10.05
    valid = _make_sealed_masked_frame(generation=2, frame_id=2, captured_at=10.04, published_at=10.05)
    assert output.submit(valid) is True
    assert len(sink.frames) == 2
    assert not _is_all_black(sink.frames[-1])
    assert sink.frame_writeable_flags[-1] is False
    assert sink.frame_contiguous_flags[-1] is True
    assert np.array_equal(sink.frames[-1][SPEAKER_BOX[1] + 10, SPEAKER_BOX[0] + 10], np.array(SPEAKER_BGR, dtype=np.uint8))
    assert np.array_equal(sink.frames[-1][5, 5], np.array([0, 0, 0], dtype=np.uint8))

    # Enrollment silhouette -> strictly rejected AND forces opaque black immediately!
    sil_img = render_safe_silhouette(SIZE, (), ())
    sil = CameraDisplayFrame(
        image=sil_img,
        state=CameraFrameState.OPAQUE_SAFE,
        generation=2,
        frame_id=3,
        captured_at=10.06,
        published_at=10.06,
        opaque=True,
        reason="target_uninitialized",
        is_silhouette=True,
    )
    now[0] = 10.06
    assert output.submit(sil) is False
    assert output.snapshot().showing_black is True
    assert _is_all_black(sink.frames[-1])

    # Send another valid frame (fid=4), then verify writable buffer forces black!
    now[0] = 10.10
    valid2 = _make_sealed_masked_frame(generation=2, frame_id=4, captured_at=10.09, published_at=10.10)
    assert output.submit(valid2) is True
    assert not _is_all_black(sink.frames[-1])

    now[0] = 10.12
    writable_bad = _make_sealed_masked_frame(generation=2, frame_id=5, captured_at=10.11, published_at=10.12, writable=True)
    assert output.submit(writable_bad) is False
    assert _is_all_black(sink.frames[-1])

    # Send another valid frame (fid=6), then verify non-contiguous buffer forces black!
    now[0] = 10.15
    valid3 = _make_sealed_masked_frame(generation=2, frame_id=6, captured_at=10.14, published_at=10.15)
    assert output.submit(valid3) is True
    assert not _is_all_black(sink.frames[-1])

    now[0] = 10.16
    noncontig_bad = _make_sealed_masked_frame(
        generation=2, frame_id=7, captured_at=10.15, published_at=10.16, non_contiguous=True
    )
    assert output.submit(noncontig_bad) is False
    assert _is_all_black(sink.frames[-1])

    # Wrong size buffer -> rejected and stays black!
    now[0] = 10.18
    wrong_size = _make_sealed_masked_frame(
        generation=2, frame_id=8, captured_at=10.17, published_at=10.18, size=(320, 180)
    )
    assert output.submit(wrong_size) is False
    assert _is_all_black(sink.frames[-1])

    output.close()
    assert sink.close_count == 1
    assert sink.send_after_close_count == 0


def test_monotonic_ttl_turns_black_via_tick_and_repeated_submit_and_blocks_replay():
    now = [20.0]
    sink = FakeVirtualCameraSink()
    output = CameraVirtualOutput(
        sink_factory=lambda *_: sink,
        clock=lambda: now[0],
        frame_ttl_s=0.40,
        max_frame_age_s=0.50,
    )
    output.start(min_generation=1)
    assert len(sink.frames) == 1 and _is_all_black(sink.frames[0])

    # Frame 1 arrives fresh at t=20.05.
    now[0] = 20.05
    f1 = _make_sealed_masked_frame(generation=1, frame_id=1, captured_at=20.04, published_at=20.05)
    assert output.submit(f1) is True
    assert len(sink.frames) == 2

    # Repeated polling with same frame within TTL does NOT re-send and stays active.
    now[0] = 20.30
    assert output.submit(f1) is True
    assert output.tick() is False
    assert len(sink.frames) == 2

    # TTL expires at t=20.46 (> 20.05 + 0.40) -> tick() sends opaque black!
    now[0] = 20.46
    assert output.tick() is True
    assert output.snapshot().showing_black is True
    assert output.snapshot().reason == "frame_ttl_expired"
    assert output.snapshot().ttl_expirations == 1
    assert len(sink.frames) == 3 and _is_all_black(sink.frames[-1])

    # Re-submitting expired f1 MUST fail and NEVER re-send!
    assert output.submit(f1) is False
    assert len(sink.frames) == 3

    # Frame 2 arrives fresh at t=20.50 -> accepted.
    now[0] = 20.50
    f2 = _make_sealed_masked_frame(generation=1, frame_id=2, captured_at=20.49, published_at=20.50)
    assert output.submit(f2) is True
    assert len(sink.frames) == 4 and not _is_all_black(sink.frames[-1])

    # Advance past TTL -> repeated submit(f2) (UI polling loop!) MUST turn black!
    now[0] = 20.95
    assert output.submit(f2) is False
    assert output.snapshot().showing_black is True
    assert output.snapshot().ttl_expirations == 2
    assert len(sink.frames) == 5 and _is_all_black(sink.frames[-1])

    # Even if clock somehow regresses, f2 CANNOT be re-sent!
    now[0] = 20.55
    assert output.submit(f2) is False
    assert len(sink.frames) == 5
    output.close()


# ---------------------------------------------------------------------------
# 3. Anti-replay after tracking loss, generation change, panic, stop, and error
# ---------------------------------------------------------------------------


def test_no_old_frame_replay_after_tracking_loss_generation_change_panic_stop_and_driver_error():
    now = [50.0]
    sinks: list[FakeVirtualCameraSink] = []

    def next_sink(*_args):
        s = FakeVirtualCameraSink()
        sinks.append(s)
        return s

    output = CameraVirtualOutput(sink_factory=next_sink, clock=lambda: now[0], frame_ttl_s=0.50)
    output.start(min_generation=2)

    # 1) Tracking loss in same generation:
    now[0] = 50.05
    f1 = _make_sealed_masked_frame(generation=2, frame_id=1, captured_at=50.04, published_at=50.05)
    assert output.submit(f1) is True
    now[0] = 50.08
    lost = _make_sealed_masked_frame(
        generation=2,
        frame_id=2,
        captured_at=50.07,
        published_at=50.08,
        opaque=True,
        state=CameraFrameState.OPAQUE_SAFE,
        reason="track_lost",
    )
    assert output.submit(lost) is False
    assert _is_all_black(sinks[-1].frames[-1])
    # Re-submitting f1 after tracking loss MUST be rejected!
    now[0] = 50.09
    assert output.submit(f1) is False
    assert _is_all_black(sinks[-1].frames[-1])

    # 2) Generation change (e.g., privacy setting change):
    now[0] = 50.10
    f3 = _make_sealed_masked_frame(generation=2, frame_id=3, captured_at=50.09, published_at=50.10)
    assert output.submit(f3) is True
    output.force_black(min_generation=3, reason="privacy_changed")
    assert _is_all_black(sinks[-1].frames[-1])
    # Late frame from gen=2 (even higher frame_id=4) MUST be rejected!
    now[0] = 50.11
    late_gen2 = _make_sealed_masked_frame(generation=2, frame_id=4, captured_at=50.10, published_at=50.11)
    assert output.submit(late_gen2) is False
    assert _is_all_black(sinks[-1].frames[-1])

    # 3) Panic:
    now[0] = 50.15
    f_gen3 = _make_sealed_masked_frame(generation=3, frame_id=1, captured_at=50.14, published_at=50.15)
    assert output.submit(f_gen3) is True
    output.force_black(min_generation=4, reason="panic")
    assert _is_all_black(sinks[-1].frames[-1])
    now[0] = 50.16
    assert output.submit(f_gen3) is False
    assert _is_all_black(sinks[-1].frames[-1])

    # 4) Output stop & restart:
    now[0] = 50.20
    f_gen4 = _make_sealed_masked_frame(generation=4, frame_id=1, captured_at=50.19, published_at=50.20)
    assert output.submit(f_gen4) is True
    stopped_view = output.stop()
    assert stopped_view.enabled is False
    assert stopped_view.blackout_confirmed_on_close is True
    assert _is_all_black(sinks[-1].frames[-1])  # Final black written before close!
    assert sinks[-1].close_count == 1
    assert output.submit(f_gen4) is False
    # Reopen virtual camera -> old f_gen4 MUST still be rejected!
    now[0] = 50.25
    output.start(min_generation=4)
    assert _is_all_black(sinks[-1].frames[0])
    assert output.submit(f_gen4) is False
    assert len(sinks[-1].frames) == 1
    output.close()

    # 5) Driver send error & restart:
    fail_sink = FakeVirtualCameraSink(fail_send_on={2}, fail_send_exc=RuntimeError("obs_shm_disconnected"))
    ok_sink_after = FakeVirtualCameraSink()
    sink_seq = iter([fail_sink, ok_sink_after])
    err_out = CameraVirtualOutput(sink_factory=lambda *_: next(sink_seq), clock=lambda: now[0], frame_ttl_s=0.50)
    now[0] = 60.0
    err_out.start(min_generation=1)
    assert len(fail_sink.frames) == 1 and _is_all_black(fail_sink.frames[0])

    now[0] = 60.05
    f_err = _make_sealed_masked_frame(generation=1, frame_id=1, captured_at=60.04, published_at=60.05)
    assert err_out.submit(f_err) is False  # Call #2 fails in driver!
    err_snap = err_out.snapshot()
    assert err_snap.enabled is False
    assert err_snap.status == "error"
    assert err_snap.blackout_confirmed_on_close is False
    assert err_snap.last_error is not None and "obs_shm_disconnected" in err_snap.last_error
    assert fail_sink.close_count == 1

    # Reopen after driver error -> f_err CANNOT be re-sent!
    now[0] = 60.10
    reopened = err_out.start(min_generation=1)
    assert reopened.enabled is True
    assert len(ok_sink_after.frames) == 1 and _is_all_black(ok_sink_after.frames[0])
    assert err_out.submit(f_err) is False
    assert len(ok_sink_after.frames) == 1
    err_out.close()


def test_driver_error_on_final_blackout_and_close_is_reported_honestly():
    now = [70.0]
    # Call 1 = initial black (ok), Call 2 = protected (ok), Call 3 = final black on close (fails!) + close fails!
    sink = FakeVirtualCameraSink(
        fail_send_on={3},
        fail_send_exc=RuntimeError("driver_hung_on_blackout"),
        fail_close=OSError("handle_close_error"),
    )
    output = CameraVirtualOutput(sink_factory=lambda *_: sink, clock=lambda: now[0], frame_ttl_s=0.50)
    output.start(min_generation=1)
    now[0] = 70.05
    f1 = _make_sealed_masked_frame(generation=1, frame_id=1, captured_at=70.04, published_at=70.05)
    assert output.submit(f1) is True

    closed = output.close()
    assert closed.enabled is False
    assert closed.status == "error"
    assert closed.blackout_confirmed_on_close is False
    assert closed.last_error is not None
    assert "driver_hung_on_blackout" in closed.last_error
    assert "handle_close_error" in closed.last_error
    assert sink.close_count == 1
    assert sink.send_after_close_count == 0


# ---------------------------------------------------------------------------
# 4. Concurrency / race condition tests: output stop/close vs delayed send
# ---------------------------------------------------------------------------


def test_race_inflight_send_with_concurrent_stop_close_and_delayed_submit():
    now = [80.0]
    # Block on call #2 (the protected frame send).
    sink = FakeVirtualCameraSink(block_on_send_call=2)
    output = CameraVirtualOutput(sink_factory=lambda *_: sink, clock=lambda: now[0], frame_ttl_s=1.0)
    output.start(min_generation=1)

    now[0] = 80.05
    f1 = _make_sealed_masked_frame(generation=1, frame_id=1, captured_at=80.04, published_at=80.05)
    f2 = _make_sealed_masked_frame(generation=1, frame_id=2, captured_at=80.05, published_at=80.06)

    results: dict[str, object] = {}

    t_send1 = Thread(target=lambda: results.__setitem__("send1", output.submit(f1)))
    t_send1.start()
    assert sink.send_entered.wait(timeout=3.0)

    # While f1 is mid-flight inside sink.send(), call stop()/close() AND launch a delayed submit(f2)!
    t_stop = Thread(target=lambda: results.__setitem__("stop", output.close()))
    t_stop.start()
    _wait_until(lambda: not output.is_active())

    t_delayed = Thread(target=lambda: results.__setitem__("delayed", output.submit(f2)))
    t_delayed.start()
    t_delayed.join(timeout=3.0)
    assert results["delayed"] is False

    # Now release the blocked in-flight send -> stop() must overwrite with black and then close!
    sink.release_send.set()
    t_send1.join(timeout=3.0)
    t_stop.join(timeout=3.0)

    assert results["send1"] is False
    assert sink.concurrent_io_violations == 0
    assert sink.send_after_close_count == 0
    assert sink.close_count == 1
    assert len(sink.frames) == 3  # [initial black, in-flight f1, final black before close]
    assert _is_all_black(sink.frames[0])
    assert _is_all_black(sink.frames[-1])
    assert output.snapshot().enabled is False
    assert output.snapshot().blackout_confirmed_on_close is True


def test_race_pre_io_delayed_submit_aborts_cleanly_after_stop_close():
    now = [90.0]
    sink = FakeVirtualCameraSink()
    entered_pre_io = Event()
    release_pre_io = Event()

    def hook(op: str) -> None:
        if op == "submit":
            entered_pre_io.set()
            release_pre_io.wait(timeout=3.0)

    output = CameraVirtualOutput(
        sink_factory=lambda *_: sink,
        clock=lambda: now[0],
        frame_ttl_s=1.0,
        _pre_io_hook=hook,
    )
    output.start(min_generation=1)
    now[0] = 90.05
    f1 = _make_sealed_masked_frame(generation=1, frame_id=1, captured_at=90.04, published_at=90.05)

    res: list[bool] = []
    t_delayed = Thread(target=lambda: res.append(output.submit(f1)))
    t_delayed.start()
    assert entered_pre_io.wait(timeout=3.0)

    # Close completes while t_delayed is suspended right after fast-path active check!
    closed_view = output.close()
    assert closed_view.enabled is False
    assert sink.close_count == 1

    # Release delayed submit -> MUST detect closed epoch under _io_lock and abort without sending!
    release_pre_io.set()
    t_delayed.join(timeout=3.0)

    assert res == [False]
    assert sink.send_after_close_count == 0
    assert sink.concurrent_io_violations == 0
    assert len(sink.frames) == 1 and _is_all_black(sink.frames[0])
    assert output.snapshot().rejected_frames >= 1


def test_race_inflight_protected_send_overwritten_by_concurrent_panic_force_black():
    now = [95.0]
    sink = FakeVirtualCameraSink(block_on_send_call=2)
    output = CameraVirtualOutput(sink_factory=lambda *_: sink, clock=lambda: now[0], frame_ttl_s=1.0)
    output.start(min_generation=1)

    now[0] = 95.05
    f1 = _make_sealed_masked_frame(generation=1, frame_id=1, captured_at=95.04, published_at=95.05)
    t_send = Thread(target=lambda: output.submit(f1))
    t_send.start()
    assert sink.send_entered.wait(timeout=3.0)

    t_panic = Thread(target=lambda: output.force_black(min_generation=2, reason="panic"))
    t_panic.start()
    _wait_until(lambda: output.snapshot().min_generation == 2)

    sink.release_send.set()
    t_send.join(timeout=3.0)
    t_panic.join(timeout=3.0)

    assert sink.concurrent_io_violations == 0
    assert len(sink.frames) == 3  # [initial black, in-flight f1, panic black]
    assert _is_all_black(sink.frames[-1])
    assert output.snapshot().showing_black is True
    assert output.snapshot().reason == "panic"
    output.close()


# ---------------------------------------------------------------------------
# 5. End-to-end Qt offscreen UI + synthetic/mock normal preview + fake sink
# ---------------------------------------------------------------------------


def test_qt_offscreen_end_to_end_virtual_output_and_synthetic_normal_preview(qt):
    now = [200.0]
    src = HeadlessMockCameraSource()
    sink = FakeVirtualCameraSink(device="Fake OBS Virtual Camera", backend="fake_obs")
    worker = CameraPrivacyWorker(
        source_factory=lambda *_: src,
        detector_factory=lambda: ScriptedCameraDetector(),
        tracker_factory=lambda: YoloInstancePersonTracker(YoloInstanceTrackerConfig(), is_real_model=False),
        clock=lambda: now[0],
        max_frame_age_s=0.50,
    )
    virtual_output = CameraVirtualOutput(
        size=worker.size,
        target_fps=worker.target_fps,
        frame_ttl_s=0.40,
        max_frame_age_s=0.50,
        sink_factory=lambda *_: sink,
        clock=lambda: now[0],
    )
    tab = CameraControlTab(worker=worker, virtual_output=virtual_output)
    try:
        tab.show()
        qt.processEvents()

        # Default OFF: toggle unchecked, sink never opened.
        assert tab.virtual_camera_toggle.isChecked() is False
        assert sink.open_count == 0

        # Start synthetic normal webcam preview and verify silhouette enrollment never leaks to virtual output.
        tab.start_camera()
        _wait_until(lambda: src.open_count == 1, qt=qt)
        tab.open_presentation()
        qt.processEvents()

        # User explicitly enables virtual camera -> opens lazily and emits initial opaque black.
        tab.virtual_camera_toggle.setChecked(True)
        qt.processEvents()
        assert tab.virtual_camera_toggle.isChecked() is True
        assert sink.open_count == 1
        assert len(sink.frames) == 1 and _is_all_black(sink.frames[-1])

        # Push candidate scene (speaker + bystander + phone) -> control preview shows silhouette,
        # presentation window AND virtual camera remain strictly opaque black!
        now[0] = 200.05
        src.push(_synthetic_scene(speaker=True, bystander_box=BYSTANDER_FAR, phone_box=PHONE_ON_SPEAKER))
        _wait_until(lambda: len(worker.snapshot().candidates) == 2, qt=qt)
        tab.present_latest()
        tab.refresh()
        qt.processEvents()
        assert tab.presentation._image.isNull()
        assert not tab.control_preview._image.isNull()
        assert _is_all_black(sink.frames[-1])
        assert virtual_output.snapshot().protected_frames_sent == 0

        # Enroll speaker #1 -> next fresh frame appears on BOTH normal preview and virtual sink!
        tab.select_button.click()
        now[0] = 200.10
        src.push(_synthetic_scene(speaker=True, bystander_box=BYSTANDER_FAR, phone_box=PHONE_ON_SPEAKER))
        _wait_until(lambda: worker.snapshot().presentation.state == CameraFrameState.PROTECTED, qt=qt)
        tab.present_latest()
        tab.refresh()
        qt.processEvents()

        assert not tab.presentation._image.isNull()
        assert virtual_output.snapshot().protected_frames_sent == 1
        sent = sink.frames[-1]
        assert np.array_equal(sent[SPEAKER_BOX[1] + 15, SPEAKER_BOX[0] + 15], np.array(SPEAKER_BGR, dtype=np.uint8))
        assert np.array_equal(sent[10, 10], np.array([0, 0, 0], dtype=np.uint8))
        assert np.array_equal(sent[BYSTANDER_FAR[1] + 20, BYSTANDER_FAR[0] + 20], np.array([0, 0, 0], dtype=np.uint8))
        assert np.array_equal(sent[PHONE_ON_SPEAKER[1] + 15, PHONE_ON_SPEAKER[0] + 15], np.array([0, 0, 0], dtype=np.uint8))

        # Closing presentation window must NOT stop virtual camera from receiving new approved frames!
        tab.presentation.close()
        now[0] = 200.15
        src.push(_synthetic_scene(speaker=True, marker=7))
        _wait_until(lambda: worker.snapshot().processed_frames >= 3, qt=qt)
        tab.present_latest()
        assert virtual_output.snapshot().protected_frames_sent == 2
        assert not _is_all_black(sink.frames[-1])

        # Changing the censor style forces black until a fresh frame is ready.
        tab.censor_style_combo.setCurrentIndex(tab.censor_style_combo.findData("pixelate"))
        assert virtual_output.snapshot().showing_black is True
        assert _is_all_black(sink.frames[-1])
        now[0] = 200.20
        src.push(_synthetic_scene(speaker=True))
        _wait_until(lambda: worker.snapshot().presentation.state == CameraFrameState.PROTECTED, qt=qt)
        tab.present_latest()
        sent = sink.frames[-1]
        assert np.array_equal(sent[SPEAKER_BOX[1] + 15, SPEAKER_BOX[0] + 15], np.array(SPEAKER_BGR, dtype=np.uint8))

        # No new frame arrives -> advance clock past TTL -> present_latest() drives blackout!
        now[0] = 200.65
        tab.present_latest()
        tab.refresh()
        assert virtual_output.snapshot().showing_black is True
        assert virtual_output.snapshot().ttl_expirations == 1
        assert _is_all_black(sink.frames[-1])

        # Re-enroll cleanly after stall gap, then verify bystander overlap forces black immediately!
        now[0] = 200.70
        src.push(_synthetic_scene(speaker=True))
        _wait_until(lambda: len(worker.snapshot().candidates) == 1, qt=qt)
        tab.refresh()
        tab.select_button.click()
        now[0] = 200.75
        src.push(_synthetic_scene(speaker=True))
        _wait_until(lambda: worker.snapshot().presentation.state == CameraFrameState.PROTECTED, qt=qt)
        tab.present_latest()
        assert not _is_all_black(sink.frames[-1])

        now[0] = 200.80
        src.push(_synthetic_scene(speaker=True, bystander_box=BYSTANDER_OVERLAP))
        _wait_until(lambda: worker.snapshot().presentation.opaque is True, qt=qt)
        tab.present_latest()
        assert virtual_output.snapshot().showing_black is True
        assert _is_all_black(sink.frames[-1])

        # Panic -> stays opaque black and stops worker.
        tab.panic()
        assert virtual_output.snapshot().showing_black is True
        assert virtual_output.snapshot().reason == "panic"
        assert _is_all_black(sink.frames[-1])
    finally:
        tab.shutdown()
        worker.join(timeout=3.0)
        tab.close()

    assert sink.close_count == 1
    assert sink.send_after_close_count == 0
    assert sink.concurrent_io_violations == 0


def test_qt_offscreen_missing_driver_and_midstream_driver_error_keep_normal_preview_running(qt):
    now = [300.0]
    src = HeadlessMockCameraSource()
    worker = CameraPrivacyWorker(
        source_factory=lambda *_: src,
        detector_factory=lambda: ScriptedCameraDetector(),
        tracker_factory=lambda: YoloInstancePersonTracker(YoloInstanceTrackerConfig(), is_real_model=False),
        clock=lambda: now[0],
        max_frame_age_s=1.0,
    )

    # First attempt: driver unavailable; second attempt: opens then fails on protected send #2.
    failing_midstream = FakeVirtualCameraSink(fail_send_on={2}, fail_send_exc=RuntimeError("virtual_cam_crashed"))
    attempts = [0]

    def sink_factory(_size, _fps):
        attempts[0] += 1
        if attempts[0] == 1:
            return FakeVirtualCameraSink(
                fail_open=VirtualCameraUnavailableError("Sanal kamera sürücüsü bulunamadı (OBS Virtual Camera yok).")
            )
        return failing_midstream

    virtual_output = CameraVirtualOutput(
        size=worker.size,
        target_fps=worker.target_fps,
        sink_factory=sink_factory,
        clock=lambda: now[0],
    )
    tab = CameraControlTab(worker=worker, virtual_output=virtual_output)
    try:
        tab.show()
        tab.open_presentation()
        qt.processEvents()

        # Start synthetic normal webcam preview and enroll speaker.
        tab.start_camera()
        _wait_until(lambda: src.open_count == 1, qt=qt)
        now[0] = 300.05
        src.push(_synthetic_scene(speaker=True))
        _wait_until(lambda: len(worker.snapshot().candidates) == 1, qt=qt)
        tab.refresh()
        tab.select_button.click()
        now[0] = 300.10
        src.push(_synthetic_scene(speaker=True))
        _wait_until(lambda: worker.snapshot().presentation.state == CameraFrameState.PROTECTED, qt=qt)
        tab.refresh()
        assert not tab.presentation._image.isNull()

        # Attempt 1: Missing driver -> clear error shown, toggle reverts OFF, normal preview CONTINUES!
        tab.virtual_camera_toggle.setChecked(True)
        qt.processEvents()
        assert tab.virtual_camera_toggle.isChecked() is False
        assert tab.virtual_camera_error.isVisible()
        assert "OBS Virtual Camera" in tab.virtual_camera_error.text()
        assert worker.snapshot().status == "running"
        assert not tab.presentation._image.isNull()
        assert not tab.control_preview._image.isNull()

        # Attempt 2: Opens (black sent), then driver crashes on next protected frame ->
        # virtual camera cleanly disables with clear error, normal preview STILL runs!
        tab.virtual_camera_toggle.setChecked(True)
        qt.processEvents()
        assert tab.virtual_camera_toggle.isChecked() is True
        assert not tab.virtual_camera_error.isVisible()

        now[0] = 300.20
        src.push(_synthetic_scene(speaker=True, marker=12))
        _wait_until(lambda: worker.snapshot().processed_frames >= 3, qt=qt)
        tab.present_latest()
        tab.refresh()
        qt.processEvents()

        assert virtual_output.snapshot().enabled is False
        assert virtual_output.snapshot().status == "error"
        assert tab.virtual_camera_toggle.isChecked() is False
        assert tab.virtual_camera_error.isVisible()
        assert "virtual_cam_crashed" in tab.virtual_camera_error.text()
        assert failing_midstream.close_count == 1
        # Normal preview keeps running and updates on subsequent synthetic frames!
        now[0] = 300.25
        src.push(_synthetic_scene(speaker=True, marker=13))
        _wait_until(lambda: worker.snapshot().processed_frames >= 4, qt=qt)
        tab.refresh()
        assert worker.snapshot().status == "running"
        assert not tab.presentation._image.isNull()
        assert not tab.control_preview._image.isNull()
    finally:
        tab.shutdown()
        worker.join(timeout=3.0)
        tab.close()


def test_control_window_global_panic_and_close_blank_and_close_virtual_camera_without_touching_screen(qt):
    src = HeadlessMockCameraSource()
    worker = CameraPrivacyWorker(
        source_factory=lambda *_: src,
        detector_factory=lambda: ScriptedCameraDetector(),
        tracker_factory=lambda: YoloInstancePersonTracker(YoloInstanceTrackerConfig(), is_real_model=False),
    )
    screen_session = FakeScreenSession()
    control = ControlWindow(
        screen_session,
        [("Ekran 1", SourceChoice(1, "test"))],
        0,
        camera_worker=worker,
    )
    fake_sink = FakeVirtualCameraSink()
    control.camera_tab.virtual_output = CameraVirtualOutput(
        size=worker.size,
        target_fps=worker.target_fps,
        sink_factory=lambda *_: fake_sink,
    )
    try:
        control.show()
        control.camera_button.click()
        cam = control.camera_tab
        assert cam.virtual_camera_toggle.isChecked() is False
        cam.start_button.click()
        _wait_until(lambda: src.open_count == 1, qt=qt)
        cam.virtual_camera_toggle.setChecked(True)
        qt.processEvents()
        assert fake_sink.open_count == 1
        assert _is_all_black(fake_sink.frames[-1])

        src.push(_synthetic_scene(speaker=True))
        _wait_until(lambda: len(worker.snapshot().candidates) == 1, qt=qt)
        cam.refresh()
        cam.select_button.click()
        src.push(_synthetic_scene(speaker=True))
        _wait_until(lambda: worker.snapshot().presentation.state == CameraFrameState.PROTECTED, qt=qt)
        cam.present_latest()
        assert not _is_all_black(fake_sink.frames[-1])

        # Global ControlWindow panic -> blanks screen + camera surfaces + virtual camera synchronously!
        control.panic()
        assert screen_session.panics == 1
        assert cam.virtual_output.snapshot().showing_black is True
        assert _is_all_black(fake_sink.frames[-1])
        assert _pixel(cam.presentation, 50, 50) == QColor("black")
    finally:
        screen_session.alive = False
        control.close()
        worker.shutdown()

    assert fake_sink.close_count == 1
    assert fake_sink.send_after_close_count == 0
