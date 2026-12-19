"""Headless mock-source and Qt offscreen tests for Phase 4 experimental webcam preview.

No physical webcam, visible GUI, virtual camera, or real personal data is used.
"""
from __future__ import annotations

from dataclasses import replace
import os
from queue import Empty, Queue
from threading import Event, current_thread
from time import perf_counter, sleep

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from camera_candidates import YoloInstancePersonTracker, YoloInstanceTrackerConfig
from camera_preview_window import (
    CAMERA_PRESENTATION_TITLE,
    CameraControlTab,
    CameraPresentationWindow,
)
from camera_privacy import CameraFrameState
from camera_session import (
    CAMERA_PREVIEW_SIZE,
    CameraBackendUnavailableError,
    CameraDisplayFrame,
    CameraPrivacyWorker,
    create_cuda_yolo_detector,
    default_camera_privacy_config,
    render_safe_silhouette,
)
from capture_session import SessionView, SourceChoice
from gui import ControlWindow
from masking import boxes_to_mask
from rapid_adapter import CUDA_PROVIDER
from sam2_tracker import TrackerPrompt
from visual_yolo import YOLO_MODEL, YoloHit, YoloResult


SIZE = CAMERA_PREVIEW_SIZE  # (640, 360)
SPEAKER_BOX = (180, 50, 140, 250)
SPEAKER_FACE = (220, 70, 60, 60)
BYSTANDER_FAR = (460, 60, 120, 240)
BYSTANDER_OVERLAP = (250, 60, 140, 240)
PHONE_ON_SPEAKER = (210, 170, 54, 72)

BG_BGR = (30, 190, 40)        # Distinct green synthetic background (must NEVER leak)
SPEAKER_BGR = (195, 130, 85)  # Distinct synthetic speaker color
FACE_BGR = (160, 195, 235)    # Distinct synthetic face color
BYSTANDER_BGR = (40, 60, 220) # Distinct red bystander color (must NEVER leak)
PHONE_BGR = (230, 220, 35)    # Distinct cyan phone color (must NEVER leak)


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


def _pixel(widget, x: int, y: int) -> QColor:
    return widget.grab().toImage().pixelColor(x, y)


def _synthetic_scene(
    *,
    speaker: bool = True,
    bystander_box=None,
    phone_box=None,
    marker: int = 0,
) -> np.ndarray:
    w, h = SIZE
    frame = np.empty((h, w, 3), dtype=np.uint8)
    frame[:, :] = BG_BGR
    if speaker:
        sx, sy, sw, sh = SPEAKER_BOX
        frame[sy:sy + sh, sx:sx + sw] = SPEAKER_BGR
        fx, fy, fw, fh = SPEAKER_FACE
        frame[fy:fy + fh, fx:fx + fw] = FACE_BGR
    if bystander_box is not None:
        bx, by, bw, bh = bystander_box
        frame[by:by + bh, bx:bx + bw] = BYSTANDER_BGR
    if phone_box is not None:
        px, py, pw, ph = phone_box
        frame[py:py + ph, px:px + pw] = PHONE_BGR
    # Encode a non-visual sequence marker in a tiny corner of the speaker for frame tracking tests.
    if speaker and marker > 0:
        frame[SPEAKER_BOX[1] + 5:SPEAKER_BOX[1] + 15, SPEAKER_BOX[0] + 5:SPEAKER_BOX[0] + 15, 0] = marker % 250
    return frame


def _box_mask(box, size=SIZE) -> np.ndarray:
    m = boxes_to_mask((box,), size)
    m.setflags(write=False)
    return m


class HeadlessMockCameraSource:
    """Thread-safe headless mock camera source that records device ownership & lifecycle."""

    def __init__(self, *, fail_open: bool = False) -> None:
        self.fail_open = fail_open
        self.open_count = 0
        self.close_count = 0
        self.read_count = 0
        self.open_thread_id: int | None = None
        self.read_thread_ids: set[int] = set()
        self.close_thread_id: int | None = None
        self._queue: Queue[tuple[bool, np.ndarray | None] | None] = Queue()
        self._closed = Event()

    def push(self, frame: np.ndarray | None, ok: bool = True) -> None:
        self._queue.put((ok, frame))

    def open(self) -> None:
        self.open_count += 1
        self.open_thread_id = current_thread().ident
        if self.fail_open:
            raise RuntimeError("mock_camera_open_failed")

    def read(self) -> tuple[bool, np.ndarray | None]:
        self.read_count += 1
        self.read_thread_ids.add(current_thread().ident)
        if self._closed.is_set():
            return False, None
        try:
            item = self._queue.get(timeout=0.02)
        except Empty:
            return True, None
        if item is None:
            return False, None
        return item

    def close(self) -> None:
        self.close_count += 1
        self.close_thread_id = current_thread().ident
        self._closed.set()
        self._queue.put(None)


class ScriptedCameraDetector:
    """Deterministic headless detector supporting scene-aware hits and synchronization hooks."""

    is_real_model = False

    def __init__(self, handler=None) -> None:
        self._handler = handler
        self.calls: list[tuple[int, bool, bool]] = []

    def scan(
        self,
        frame_id: int,
        image: np.ndarray,
        *,
        include_masks: bool = True,
        qr_fallback: bool = True,
    ) -> YoloResult:
        self.calls.append((frame_id, include_masks, qr_fallback))
        if self._handler is not None:
            return self._handler(frame_id, image, include_masks, qr_fallback)
        return _detect_synthetic(frame_id, image)


def _detect_synthetic(frame_id: int, image: np.ndarray) -> YoloResult:
    """Inspect synthetic colored rectangles in the lossless test frame to produce exact hits."""
    hits: list[YoloHit] = []
    # Check speaker
    sx, sy, sw, sh = SPEAKER_BOX
    if np.array_equal(image[sy + 2, sx + 2], np.array(SPEAKER_BGR, dtype=np.uint8)):
        hits.append(YoloHit(SPEAKER_BOX, "person", 0.94, _box_mask(SPEAKER_BOX)))
        fx, fy, fw, fh = SPEAKER_FACE
        if np.array_equal(image[fy + 2, fx + 2], np.array(FACE_BGR, dtype=np.uint8)):
            hits.append(YoloHit(SPEAKER_FACE, "face", 0.91, _box_mask(SPEAKER_FACE)))
    # Check far bystander
    bx, by, bw, bh = BYSTANDER_FAR
    if np.array_equal(image[by + 2, bx + 2], np.array(BYSTANDER_BGR, dtype=np.uint8)):
        hits.append(YoloHit(BYSTANDER_FAR, "person", 0.90, _box_mask(BYSTANDER_FAR)))
    # Check overlapping bystander
    ox, oy, ow, oh = BYSTANDER_OVERLAP
    if np.array_equal(image[oy + 2, ox + ow - 3], np.array(BYSTANDER_BGR, dtype=np.uint8)):
        hits.append(YoloHit(BYSTANDER_OVERLAP, "person", 0.89, _box_mask(BYSTANDER_OVERLAP)))
    # Check phone on speaker
    px, py, pw, ph = PHONE_ON_SPEAKER
    if np.array_equal(image[py + 2, px + 2], np.array(PHONE_BGR, dtype=np.uint8)):
        hits.append(YoloHit(PHONE_ON_SPEAKER, "cell_phone", 0.92, _box_mask(PHONE_ON_SPEAKER)))
    return YoloResult(frame_id=frame_id, size=SIZE, hits=tuple(hits), elapsed_ms=1.5)


class FakeScreenSession:
    """Minimal screen session stub for testing ControlWindow integration."""

    def __init__(self) -> None:
        self.view = SessionView()
        self.alive = True
        self.exits = 0
        self.panics = 0

    def snapshot(self):
        return self.view

    def configure(self, *_args, **_kwargs):
        pass

    def apply_profile(self, *_args, **_kwargs):
        pass

    def set_share_window(self, *_args):
        pass

    def set_preview_window(self, *_args):
        pass

    def suspend(self, *, blackout=False):
        if blackout:
            self.panics += 1
        self.view = replace(self.view, status="panic" if blackout else "paused", output=None)

    def resume(self):
        pass

    def rehearsal(self):
        return None

    def shutdown(self):
        self.exits += 1

    def is_alive(self):
        return self.alive


def _wait_until(predicate, timeout: float = 3.0, qt=None) -> None:
    deadline = perf_counter() + timeout
    while perf_counter() < deadline:
        if qt is not None:
            qt.processEvents()
        if predicate():
            return
        sleep(0.01)
    assert predicate(), "Timed out waiting for condition"


# ---------------------------------------------------------------------------
# 1. Config, opt-in lifecycle, device ownership, and bounded latest frames
# ---------------------------------------------------------------------------


def test_default_config_enforces_qr_fallback_and_opaque_reconstruction():
    cfg = default_camera_privacy_config()
    assert cfg.style == "solid"
    assert cfg.priority_style == "solid"
    assert cfg.mask_background is True
    assert cfg.qr_fallback is True
    assert cfg.include_yolo_masks is True
    assert cfg.fail_closed_on_bystander_overlap is True
    assert cfg.require_yolo_person_confirmation is True
    assert cfg.feather == 0
    assert cfg.background_dilation == 0


def test_opt_in_no_hardware_opened_before_start_and_worker_owns_device():
    sources: list[HeadlessMockCameraSource] = []
    detector_inits = 0

    def source_factory(idx, sz, fps):
        src = HeadlessMockCameraSource()
        sources.append(src)
        return src

    def detector_factory():
        nonlocal detector_inits
        detector_inits += 1
        return ScriptedCameraDetector()

    worker = CameraPrivacyWorker(
        source_factory=source_factory,
        detector_factory=detector_factory,
        tracker_factory=lambda: YoloInstancePersonTracker(YoloInstanceTrackerConfig(), is_real_model=False),
    )
    # Before explicit start(): ZERO hardware open, ZERO model init, output opaque!
    snap = worker.snapshot()
    assert snap.status == "stopped"
    assert snap.presentation.opaque is True
    assert snap.control_preview.opaque is True
    assert sources == []
    assert detector_inits == 0
    assert not worker.is_alive()

    # Start explicitly -> detector initialized, device opened on dedicated worker reader thread.
    worker.start(0)
    _wait_until(lambda: len(sources) == 1 and sources[0].open_count == 1)
    src = sources[0]
    src.push(_synthetic_scene(speaker=True))
    _wait_until(lambda: worker.snapshot().processed_frames >= 1)

    stopped = worker.stop()
    assert stopped.status == "stopped"
    assert stopped.presentation.opaque is True
    worker.join(timeout=3.0)

    assert detector_inits == 1
    assert src.open_count == 1
    assert src.close_count == 1
    main_tid = current_thread().ident
    assert src.open_thread_id is not None and src.open_thread_id != main_tid
    assert src.read_thread_ids == {src.open_thread_id}
    assert src.close_thread_id == src.open_thread_id


def test_bounded_latest_frames_drops_backlog_instead_of_queuing():
    src = HeadlessMockCameraSource()
    first_entered = Event()
    release_first = Event()
    seen_markers: list[int] = []

    def handler(frame_id, image, include_masks, qr_fallback):
        marker = int(image[SPEAKER_BOX[1] + 8, SPEAKER_BOX[0] + 8, 0])
        seen_markers.append(marker)
        if frame_id == 1:
            first_entered.set()
            release_first.wait(timeout=3.0)
        return _detect_synthetic(frame_id, image)

    worker = CameraPrivacyWorker(
        source_factory=lambda *_: src,
        detector_factory=lambda: ScriptedCameraDetector(handler),
        tracker_factory=lambda: YoloInstancePersonTracker(YoloInstanceTrackerConfig(), is_real_model=False),
        max_frame_age_s=5.0,
    )
    try:
        worker.start(0)
        _wait_until(lambda: src.open_count == 1)
        src.push(_synthetic_scene(speaker=True, marker=1))
        assert first_entered.wait(timeout=3.0)

        # Push 10 newer frames while frame 1 is blocked in inference -> bounded 1-slot must drop older ones.
        for m in range(2, 12):
            src.push(_synthetic_scene(speaker=True, marker=m))
        _wait_until(lambda: worker.snapshot().dropped_frames >= 8)

        release_first.set()
        _wait_until(lambda: 11 in seen_markers)
        snap = worker.snapshot()
        assert snap.dropped_frames >= 8
        assert seen_markers[0] == 1
        assert seen_markers[-1] == 11
        assert len(seen_markers) < 5  # Intermediate frames were dropped, not queued!
    finally:
        release_first.set()
        worker.shutdown()


# ---------------------------------------------------------------------------
# 2. Safe silhouette enrollment, zero raw pixels, opaque aperture reconstruction
# ---------------------------------------------------------------------------


def test_no_raw_frame_in_silhouette_and_opaque_aperture_reconstruction():
    src = HeadlessMockCameraSource()
    detector = ScriptedCameraDetector()
    worker = CameraPrivacyWorker(
        source_factory=lambda *_: src,
        detector_factory=lambda: detector,
        tracker_factory=lambda: YoloInstancePersonTracker(YoloInstanceTrackerConfig(), is_real_model=False),
    )
    try:
        worker.start(0)
        _wait_until(lambda: src.open_count == 1)
        # Scene with speaker + far bystander + phone on speaker.
        src.push(_synthetic_scene(speaker=True, bystander_box=BYSTANDER_FAR, phone_box=PHONE_ON_SPEAKER))
        _wait_until(lambda: len(worker.snapshot().candidates) == 2)

        snap = worker.snapshot()
        # QR fallback & instance masks must be ON!
        assert detector.calls[-1][1:] == (True, True)
        # Presentation is strictly 100% OPAQUE before enrollment (no silhouette, no raw!).
        assert snap.presentation.opaque is True
        assert snap.presentation.is_silhouette is False
        assert np.all(snap.presentation.image == 0)

        # Control preview is a 100% synthetic silhouette: ZERO raw scene colors anywhere!
        assert snap.control_preview.is_silhouette is True
        assert not snap.control_preview.image.flags.writeable
        for forbidden_bgr in (BG_BGR, SPEAKER_BGR, FACE_BGR, BYSTANDER_BGR, PHONE_BGR):
            matches = np.all(snap.control_preview.image == np.array(forbidden_bgr, dtype=np.uint8), axis=2)
            assert not np.any(matches), f"Raw color {forbidden_bgr} leaked into silhouette!"

        # Candidates are sorted left-to-right: #1 = speaker, #2 = far bystander.
        assert snap.candidates[0].bounds == SPEAKER_BOX
        assert snap.candidates[1].bounds == BYSTANDER_FAR

        # Select candidate #1 (speaker) -> synchronous opaque until next frame confirms.
        sel_view = worker.select_candidate(1)
        assert sel_view is not None and sel_view.presentation.opaque is True
        assert sel_view.presentation.reason == "target_selecting"

        # Next frame confirms enrollment & reconstructs ONLY the selected aperture!
        src.push(_synthetic_scene(speaker=True, bystander_box=BYSTANDER_FAR, phone_box=PHONE_ON_SPEAKER))
        _wait_until(lambda: worker.snapshot().presentation.state == CameraFrameState.PROTECTED)

        protected = worker.snapshot()
        img = protected.presentation.image
        assert protected.target_selected is True
        assert protected.presentation.opaque is False
        assert protected.presentation.is_silhouette is False
        assert img.flags.owndata and not img.flags.writeable

        # Inside speaker (away from phone) -> visible speaker pixels.
        assert np.array_equal(img[SPEAKER_BOX[1] + 15, SPEAKER_BOX[0] + 15], np.array(SPEAKER_BGR, dtype=np.uint8))
        # Background -> 100% opaque black (0, 0, 0).
        assert np.array_equal(img[10, 10], np.array([0, 0, 0], dtype=np.uint8))
        # Bystander -> 100% opaque black (0, 0, 0).
        assert np.array_equal(img[BYSTANDER_FAR[1] + 30, BYSTANDER_FAR[0] + 30], np.array([0, 0, 0], dtype=np.uint8))
        # Priority phone ON speaker -> 100% opaque black (0, 0, 0), overriding allow_mask!
        assert np.array_equal(
            img[PHONE_ON_SPEAKER[1] + 20, PHONE_ON_SPEAKER[0] + 20],
            np.array([0, 0, 0], dtype=np.uint8),
        )
        assert "priority:cell_phone" in protected.presentation.protected_labels
        assert "bystander:person" in protected.presentation.protected_labels
    finally:
        worker.shutdown()


# ---------------------------------------------------------------------------
# 3. Fail-closed guards: loss, overlap, stale clock, errors, CUDA unavailable
# ---------------------------------------------------------------------------


def test_target_loss_bystander_overlap_and_capture_error_force_opaque():
    src = HeadlessMockCameraSource()
    worker = CameraPrivacyWorker(
        source_factory=lambda *_: src,
        detector_factory=lambda: ScriptedCameraDetector(),
        tracker_factory=lambda: YoloInstancePersonTracker(YoloInstanceTrackerConfig(), is_real_model=False),
    )
    try:
        worker.start(0)
        _wait_until(lambda: src.open_count == 1)
        src.push(_synthetic_scene(speaker=True))
        _wait_until(lambda: len(worker.snapshot().candidates) == 1)
        worker.select_candidate(1)
        src.push(_synthetic_scene(speaker=True))
        _wait_until(lambda: worker.snapshot().presentation.state == CameraFrameState.PROTECTED)

        # Bystander overlap -> immediate opaque fail-closed!
        src.push(_synthetic_scene(speaker=True, bystander_box=BYSTANDER_OVERLAP))
        _wait_until(lambda: worker.snapshot().presentation.opaque is True)
        assert worker.snapshot().presentation.reason in ("bystander_overlap", "track_ambiguous", "tracker_ambiguous")
        assert np.all(worker.snapshot().presentation.image == 0)

        # Reset and re-enroll cleanly, then trigger target loss.
        worker.reset_target()
        src.push(_synthetic_scene(speaker=True))
        _wait_until(lambda: len(worker.snapshot().candidates) == 1)
        worker.select_candidate(1)
        src.push(_synthetic_scene(speaker=True))
        _wait_until(lambda: worker.snapshot().presentation.state == CameraFrameState.PROTECTED)

        # Target disappears -> immediate opaque fail-closed!
        src.push(_synthetic_scene(speaker=False))
        _wait_until(lambda: worker.snapshot().presentation.opaque is True)
        assert np.all(worker.snapshot().presentation.image == 0)

        # Capture read failure -> error state + opaque!
        src.push(None, ok=False)
        _wait_until(lambda: worker.snapshot().status == "error")
        err_snap = worker.snapshot()
        assert err_snap.presentation.opaque is True
        assert err_snap.last_error is not None
    finally:
        worker.shutdown()


def test_stale_timestamp_frame_is_rejected_and_forces_opaque():
    now = [100.0]
    src = HeadlessMockCameraSource()
    in_scan = Event()
    release_scan = Event()

    def handler(frame_id, image, include_masks, qr_fallback):
        if frame_id == 3:
            in_scan.set()
            release_scan.wait(timeout=3.0)
        return _detect_synthetic(frame_id, image)

    worker = CameraPrivacyWorker(
        source_factory=lambda *_: src,
        detector_factory=lambda: ScriptedCameraDetector(handler),
        tracker_factory=lambda: YoloInstancePersonTracker(YoloInstanceTrackerConfig(), is_real_model=False),
        max_frame_age_s=0.25,
        clock=lambda: now[0],
    )
    try:
        worker.start(0)
        _wait_until(lambda: src.open_count == 1)
        src.push(_synthetic_scene(speaker=True))
        _wait_until(lambda: len(worker.snapshot().candidates) == 1)

        worker.select_candidate(1)
        src.push(_synthetic_scene(speaker=True))
        _wait_until(lambda: worker.snapshot().presentation.state == CameraFrameState.PROTECTED)

        # Frame 3 enters detector at t=100.0; advance clock by 1.0s (> 0.25s) before it completes!
        src.push(_synthetic_scene(speaker=True))
        assert in_scan.wait(timeout=3.0)
        now[0] = 101.0
        release_scan.set()

        _wait_until(lambda: worker.snapshot().presentation.reason == "stale_frame")
        snap = worker.snapshot()
        assert snap.presentation.opaque is True
        assert snap.stale_results_dropped >= 1
        assert np.all(snap.presentation.image == 0)
    finally:
        release_scan.set()
        worker.shutdown()


def test_cuda_unavailable_surfaces_clear_error_without_opening_hardware(qt):
    sources: list[HeadlessMockCameraSource] = []

    def fail_cuda():
        raise CameraBackendUnavailableError(
            "CUDA kullanılamıyor: YOLOE GPU oturumu başlatılamadı."
        )

    worker = CameraPrivacyWorker(
        source_factory=lambda *_: sources.append(HeadlessMockCameraSource()) or sources[-1],
        detector_factory=fail_cuda,
    )
    tab = CameraControlTab(worker=worker)
    try:
        tab.show()
        tab.open_presentation()
        qt.processEvents()
        tab.start_camera()
        _wait_until(lambda: worker.snapshot().status == "error", qt=qt)
        tab.refresh()
        qt.processEvents()

        assert sources == []  # Hardware was NEVER opened!
        assert tab.error_notice.isVisible()
        assert "CUDA" in tab.error_notice.text()
        assert _pixel(tab.presentation, 100, 100) == QColor("black")
        assert _pixel(tab.control_preview, 100, 100) == QColor("black")
    finally:
        tab.shutdown()
        worker.join(timeout=3.0)
        tab.close()


# ---------------------------------------------------------------------------
# 4. Concurrent panic, stop, and privacy-change late-result prevention (Qt offscreen)
# ---------------------------------------------------------------------------


def test_concurrent_panic_forces_opaque_synchronously_and_blocks_late_protected_result(qt):
    src = HeadlessMockCameraSource()
    in_flight = Event()
    release = Event()

    def handler(frame_id, image, include_masks, qr_fallback):
        if frame_id == 3:
            in_flight.set()
            release.wait(timeout=3.0)
        return _detect_synthetic(frame_id, image)

    worker = CameraPrivacyWorker(
        source_factory=lambda *_: src,
        detector_factory=lambda: ScriptedCameraDetector(handler),
        tracker_factory=lambda: YoloInstancePersonTracker(YoloInstanceTrackerConfig(), is_real_model=False),
        max_frame_age_s=5.0,
    )
    screen_session = FakeScreenSession()
    control = ControlWindow(
        screen_session,
        [("Ekran 1", SourceChoice(1, "test"))],
        0,
        camera_worker=worker,
    )
    try:
        control.show()
        control.camera_button.click()
        cam = control.camera_tab
        cam.open_presentation()
        qt.processEvents()

        assert cam.presentation.isWindow() and cam.presentation.parent() is None
        assert cam.presentation.windowTitle() == CAMERA_PRESENTATION_TITLE
        assert _pixel(cam.presentation, 50, 50) == QColor("black")

        # Start, wait for candidate, enroll via explicit dropdown + button.
        cam.start_button.click()
        _wait_until(lambda: src.open_count == 1, qt=qt)
        src.push(_synthetic_scene(speaker=True))
        _wait_until(lambda: len(worker.snapshot().candidates) == 1, qt=qt)
        cam.refresh()
        assert cam.select_button.isEnabled()
        assert cam.presentation._image.isNull()  # Presentation stays black during silhouette selection!

        cam.select_button.click()
        src.push(_synthetic_scene(speaker=True))
        _wait_until(lambda: worker.snapshot().presentation.state == CameraFrameState.PROTECTED, qt=qt)
        cam.refresh()
        qt.processEvents()
        assert not cam.presentation._image.isNull()

        # Trigger frame 3 and hold it mid-flight inside detector.
        src.push(_synthetic_scene(speaker=True))
        assert in_flight.wait(timeout=3.0)

        # Trigger GLOBAL panic on ControlWindow while frame 3 is mid-flight!
        gen_before = worker.snapshot().generation
        control.panic()
        # SYNCHRONOUSLY opaque BEFORE frame 3 even completes!
        assert screen_session.panics == 1
        assert worker.snapshot().status == "panic"
        assert worker.snapshot().generation > gen_before
        assert worker.snapshot().presentation.opaque is True
        assert cam.presentation._image.isNull()
        assert cam.control_preview._image.isNull()
        assert _pixel(cam.presentation, 320, 180) == QColor("black")

        # Release the late frame 3 result -> MUST be rejected and NEVER unblank!
        release.set()
        worker.join(timeout=3.0)
        cam.present_latest()
        cam.refresh()
        qt.processEvents()

        assert worker.snapshot().stale_results_dropped >= 1
        assert worker.snapshot().status == "panic"
        assert worker.snapshot().presentation.opaque is True
        assert cam.presentation._image.isNull()
        assert _pixel(cam.presentation, 320, 180) == QColor("black")
    finally:
        release.set()
        screen_session.alive = False
        control.close()
        worker.shutdown()


def test_privacy_change_forces_opaque_synchronously_and_blocks_late_old_config(qt):
    src = HeadlessMockCameraSource()
    in_flight = Event()
    release = Event()

    def handler(frame_id, image, include_masks, qr_fallback):
        if frame_id == 3:
            in_flight.set()
            release.wait(timeout=3.0)
        return _detect_synthetic(frame_id, image)

    worker = CameraPrivacyWorker(
        source_factory=lambda *_: src,
        detector_factory=lambda: ScriptedCameraDetector(handler),
        tracker_factory=lambda: YoloInstancePersonTracker(YoloInstanceTrackerConfig(), is_real_model=False),
        max_frame_age_s=5.0,
    )
    tab = CameraControlTab(worker=worker)
    try:
        tab.show()
        tab.open_presentation()
        qt.processEvents()

        tab.start_camera()
        _wait_until(lambda: src.open_count == 1, qt=qt)
        src.push(_synthetic_scene(speaker=True))
        _wait_until(lambda: len(worker.snapshot().candidates) == 1, qt=qt)
        tab.refresh()
        tab.select_button.click()
        src.push(_synthetic_scene(speaker=True))
        _wait_until(lambda: worker.snapshot().presentation.state == CameraFrameState.PROTECTED, qt=qt)
        tab.refresh()
        # With protect_selected_face=False, face pixels are visible inside selected speaker.
        assert np.array_equal(
            worker.snapshot().presentation.image[SPEAKER_FACE[1] + 20, SPEAKER_FACE[0] + 20],
            np.array(FACE_BGR, dtype=np.uint8),
        )

        # Hold frame 3 mid-flight under the original privacy settings.
        src.push(_synthetic_scene(speaker=True))
        assert in_flight.wait(timeout=3.0)

        # Change privacy settings synchronously while frame 3 is mid-flight.
        gen_before = worker.snapshot().generation
        tab.censor_style_combo.setCurrentIndex(tab.censor_style_combo.findData("pixelate"))
        # Immediately opaque synchronously!
        assert worker.snapshot().generation > gen_before
        assert worker.snapshot().presentation.opaque is True
        assert worker.snapshot().presentation.reason == "privacy_changed"
        assert tab.presentation._image.isNull()
        assert tab.control_preview._image.isNull()

        # Release frame 3 (old config!) -> MUST be discarded!
        release.set()
        _wait_until(lambda: worker.snapshot().stale_results_dropped >= 1, qt=qt)
        tab.refresh()
        assert tab.presentation._image.isNull()

        # A fresh frame uses the new privacy settings and keeps the selected face visible.
        src.push(_synthetic_scene(speaker=True))
        _wait_until(lambda: worker.snapshot().presentation.state == CameraFrameState.PROTECTED, qt=qt)
        snap = worker.snapshot()
        assert snap.censor_style == "pixelate"
        assert np.array_equal(
            snap.presentation.image[SPEAKER_FACE[1] + 20, SPEAKER_FACE[0] + 20],
            np.array(FACE_BGR, dtype=np.uint8),
        )
        assert np.array_equal(
            snap.presentation.image[SPEAKER_BOX[1] + 15, SPEAKER_BOX[0] + 15],
            np.array(SPEAKER_BGR, dtype=np.uint8),
        )
    finally:
        release.set()
        tab.shutdown()
        worker.join(timeout=3.0)
        tab.close()


def test_concurrent_stop_forces_opaque_synchronously_blocks_late_result_and_closes_device(qt):
    src = HeadlessMockCameraSource()
    in_flight = Event()
    release = Event()

    def handler(frame_id, image, include_masks, qr_fallback):
        if frame_id == 3:
            in_flight.set()
            release.wait(timeout=3.0)
        return _detect_synthetic(frame_id, image)

    worker = CameraPrivacyWorker(
        source_factory=lambda *_: src,
        detector_factory=lambda: ScriptedCameraDetector(handler),
        tracker_factory=lambda: YoloInstancePersonTracker(YoloInstanceTrackerConfig(), is_real_model=False),
        max_frame_age_s=5.0,
    )
    tab = CameraControlTab(worker=worker)
    try:
        tab.show()
        tab.open_presentation()
        qt.processEvents()
        tab.start_camera()
        _wait_until(lambda: src.open_count == 1, qt=qt)
        src.push(_synthetic_scene(speaker=True))
        _wait_until(lambda: len(worker.snapshot().candidates) == 1, qt=qt)
        tab.refresh()
        tab.select_button.click()
        src.push(_synthetic_scene(speaker=True))
        _wait_until(lambda: worker.snapshot().presentation.state == CameraFrameState.PROTECTED, qt=qt)
        tab.refresh()
        assert not tab.presentation._image.isNull()

        src.push(_synthetic_scene(speaker=True))
        assert in_flight.wait(timeout=3.0)

        tab.stop_camera()
        # Synchronously opaque before late frame finishes!
        assert worker.snapshot().status == "stopped"
        assert worker.snapshot().presentation.opaque is True
        assert tab.presentation._image.isNull()
        assert _pixel(tab.presentation, 320, 180) == QColor("black")

        release.set()
        worker.join(timeout=3.0)
        tab.present_latest()
        tab.refresh()
        qt.processEvents()

        assert src.close_count == 1
        assert worker.snapshot().stale_results_dropped >= 1
        assert worker.snapshot().presentation.opaque is True
        assert tab.presentation._image.isNull()
    finally:
        release.set()
        tab.shutdown()
        worker.join(timeout=3.0)
        tab.close()


# ---------------------------------------------------------------------------
# 5. Presentation window surface security guards
# ---------------------------------------------------------------------------


def test_presentation_window_rejects_raw_silhouette_writable_and_stale_generation(qt):
    win = CameraPresentationWindow()
    try:
        win.show()
        qt.processEvents()
        assert _pixel(win, 50, 50) == QColor("black")

        # Raw numpy array -> TypeError
        raw = _synthetic_scene(speaker=True)
        with pytest.raises(TypeError):
            win.present(raw)  # type: ignore[arg-type]

        # Silhouette frame -> rejected on presentation window!
        sil_img = render_safe_silhouette(SIZE, (), ())
        sil_frame = CameraDisplayFrame(
            image=sil_img,
            state=CameraFrameState.OPAQUE_SAFE,
            generation=2,
            frame_id=1,
            captured_at=1.0,
            published_at=1.01,
            opaque=True,
            reason="target_uninitialized",
            is_silhouette=True,
        )
        assert win.present(sil_frame) is False
        assert win._image.isNull()
        assert _pixel(win, 50, 50) == QColor("black")

        # Writable buffer -> rejected!
        writable = _synthetic_scene(speaker=True)
        writable_frame = CameraDisplayFrame(
            image=writable,
            state=CameraFrameState.PROTECTED,
            generation=3,
            frame_id=2,
            captured_at=2.0,
            published_at=2.01,
            opaque=False,
            reason="ok",
            is_silhouette=False,
        )
        assert win.present(writable_frame) is False
        assert win._image.isNull()

        # Sealed valid protected frame at gen=4 renders, then force_opaque(5) blocks gen=4!
        sealed = _synthetic_scene(speaker=True)
        sealed.setflags(write=False)
        valid_frame = CameraDisplayFrame(
            image=sealed,
            state=CameraFrameState.PROTECTED,
            generation=4,
            frame_id=3,
            captured_at=3.0,
            published_at=3.01,
            opaque=False,
            reason="ok",
            is_silhouette=False,
        )
        assert win.present(valid_frame) is True
        assert not win._image.isNull()

        win.force_opaque(min_generation=5)
        assert win._image.isNull()
        assert _pixel(win, 50, 50) == QColor("black")
        # Stale generation=4 frame MUST be ignored!
        assert win.present(valid_frame) is False
        assert win._image.isNull()
    finally:
        win.close()


def test_click_selection_on_safe_silhouette_and_ambiguous_overlap_refusal(qt):
    src = HeadlessMockCameraSource()
    # Two overlapping person boxes for ambiguity test on frame 1, separated on frame 2.
    def handler(frame_id, image, include_masks, qr_fallback):
        if frame_id == 1:
            return YoloResult(
                frame_id=frame_id,
                size=SIZE,
                hits=(
                    YoloHit(SPEAKER_BOX, "person", 0.94, _box_mask(SPEAKER_BOX)),
                    YoloHit(BYSTANDER_OVERLAP, "person", 0.91, _box_mask(BYSTANDER_OVERLAP)),
                ),
            )
        return _detect_synthetic(frame_id, image)

    worker = CameraPrivacyWorker(
        source_factory=lambda *_: src,
        detector_factory=lambda: ScriptedCameraDetector(handler),
        tracker_factory=lambda: YoloInstancePersonTracker(YoloInstanceTrackerConfig(), is_real_model=False),
    )
    tab = CameraControlTab(worker=worker)
    try:
        tab.show()
        qt.processEvents()
        tab.start_camera()
        _wait_until(lambda: src.open_count == 1, qt=qt)
        src.push(_synthetic_scene(speaker=True))
        _wait_until(lambda: len(worker.snapshot().candidates) == 2, qt=qt)

        # Clicking in overlap region between SPEAKER_BOX (180..320) and BYSTANDER_OVERLAP (250..390) is refused!
        assert worker.select_candidate_at(280, 120) is None
        assert worker.snapshot().presentation.opaque is True

        # Clicking uniquely inside SPEAKER_BOX (x=200, y=120) triggers selection!
        res = worker.select_candidate_at(200, 120)
        assert res is not None and res.presentation.reason == "target_selecting"
        src.push(_synthetic_scene(speaker=True))
        _wait_until(lambda: worker.snapshot().presentation.state == CameraFrameState.PROTECTED, qt=qt)
        assert worker.snapshot().target_selected is True
    finally:
        tab.shutdown()
        worker.join(timeout=3.0)
        tab.close()


# ---------------------------------------------------------------------------
# 6. Headless entry-point & real .venv-rapid CUDA YOLOE verification (no webcam)
# ---------------------------------------------------------------------------


def test_real_entry_point_wires_camera_tab_without_touching_screen_sharing_or_webcam(qt):
    from main import parse_args

    args = parse_args(["--gui"])
    assert args.gui is True

    screen_session = FakeScreenSession()
    control = ControlWindow(screen_session, [("Ekran 1", SourceChoice(1, "test"))], 0)
    try:
        # Screen sharing remains the default tab (index 0) and unchanged.
        assert control.tabs.currentIndex() == 0
        assert control.tabs.count() == 4
        assert control.camera_tab.worker.snapshot().status == "stopped"
        assert not control.camera_tab.is_alive()
        assert not control.camera_tab.presentation.isVisible()
    finally:
        screen_session.alive = False
        control.close()


def test_venv_rapid_cuda_yoloe_detector_loads_without_venv_webcam():
    if not YOLO_MODEL.is_file():
        pytest.skip("Local YOLOE ONNX model not present")
    try:
        detector = create_cuda_yolo_detector()
    except CameraBackendUnavailableError as exc:
        pytest.skip(f"CUDA unavailable in test host: {exc}")
    assert CUDA_PROVIDER in detector.session.get_providers()
    # Smoke-check a single lossless synthetic 640x360 frame with QR fallback ON (no webcam/personal data).
    frame = _synthetic_scene(speaker=True)
    res = detector.scan(1, frame, include_masks=True, qr_fallback=True)
    assert res.error is None
    assert res.size == SIZE
