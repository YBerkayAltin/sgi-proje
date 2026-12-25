import ctypes
import logging
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from ctypes import wintypes
from dataclasses import dataclass, replace
from threading import Condition, Event, Lock, Thread
from time import perf_counter
from typing import Literal

import cv2
import numpy as np
from mss import MSS, ScreenShotError
from mss.models import Monitor

from capture import (DXCAM_TARGET_FPS, DxcamCapture, capture_bgr, capture_region, capture_source,
                     dominant_move_shift, select_monitor)
from change_detection import Rectangle
from config import OcrConfig, OcrDevice
from coverage_diagnostics import configured_diagnostics
from masking import MaskPolicy, require_box
from metrics import FpsMeter
from notification_shield import detect_notification_boxes
from ocr import Image
from ocr_worker import OcrWorker
from regional import Plan, RegionalConfig
from safe_frame import CaptureSource, FrameState, SafeFrameManager, SafeOutput
from sensitive import intersection_area
from sensitive_rules import Category, Status
from uia_fields import UiaFieldMonitor
from window_capture import WindowCapture, WindowTarget, window_state

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SourceChoice:
    number: int
    monitor_id: str | None
    crop: Rectangle | None = None
    left_half: bool = False
    window: WindowTarget | None = None


def resolve_source(choice: SourceChoice) -> tuple[Monitor, Monitor]:
    if choice.window is not None:
        raise ValueError("Pencere kaynağı bir monitör bölgesi değil.")
    # MSS caches monitor discovery per instance. Capture uses its own persistent instance.
    with MSS() as discovery:
        if choice.monitor_id:
            monitor = next((item for item in discovery.monitors[1:]
                            if item.get("unique_id") == choice.monitor_id), None)
            if monitor is None:
                raise ValueError("Seçilen ekran kullanılamıyor.")
        else:
            monitor = select_monitor(discovery, choice.number)
        crop = (0, 0, monitor["width"] // 2, monitor["height"]) if choice.left_half else choice.crop
        return monitor, capture_region(monitor, crop)


def share_overlaps(hwnd: int | None, region: Rectangle) -> bool:
    if hwnd is None:
        return False
    if sys.platform != "win32":
        return True  # Physical window bounds are only queried on Windows.

    user = ctypes.windll.user32
    handle = wintypes.HWND(hwnd)
    if not user.IsWindow(handle):
        return True
    if not user.IsWindowVisible(handle) or user.IsIconic(handle):
        return False

    rect = wintypes.RECT()
    dwm = ctypes.windll.dwmapi
    # DWMWA_EXTENDED_FRAME_BOUNDS uses physical pixels, including on mixed-DPI desktops.
    if dwm.DwmGetWindowAttribute(handle, 9, ctypes.byref(rect), ctypes.sizeof(rect)) != 0:
        return True
    width, height = rect.right - rect.left, rect.bottom - rect.top
    return min(width, height) <= 0 or intersection_area((rect.left, rect.top, width, height), region) > 0


@dataclass(frozen=True)
class SessionView:
    output: SafeOutput | None = None
    capture_fps: float | None = None
    status: str = "stopped"
    last_error: str | None = None
    ocr_device: str = "cpu"
    ocr_fallback: bool = False
    capture_backend: str = "mss"
    capture_fallback: bool = False
    distinct_fps: float | None = None
    capture_count: int = 0
    distinct_count: int = 0
    model_state: str = "waiting"
    gpu_name: str | None = None
    source: CaptureSource | None = None
    approved_fps: float | None = None
    interim: SafeOutput | None = None


@dataclass(frozen=True)
class CaptureRequest:
    frame_id: int
    generation: int
    source: CaptureSource
    backend: str
    native_ticks: int | None
    captured_at: float
    capture_done_at: float


@dataclass(frozen=True)
class Rehearsal:
    generation: int
    armed_at: float
    changed_at: float | None = None
    capture_ms: float | None = None
    ocr_done_ms: float | None = None
    publication_ms: float | None = None
    mask_count: int = 0
    guarded_count: int = 0
    interruption: str | None = None


INTERIM_MAX_LAG_S = 0.35


def _images_differ(first: Image, second: Image) -> bool:
    if first is second:
        return False
    if first.shape != second.shape or first.dtype != second.dtype:
        return True
    if first.flags.c_contiguous and second.flags.c_contiguous:
        return memoryview(first).cast("B") != memoryview(second).cast("B")
    return not np.array_equal(first, second)


@dataclass(frozen=True)
class _InterimJob:
    epoch: int
    generation: int
    source: CaptureSource
    backend: str
    size: tuple[int, int]
    policy: MaskPolicy
    regional: RegionalConfig
    base_frame_id: int
    base_captured_at: float
    base_raw: Image
    latest_seq: int
    image: Image
    observed: float
    plan: Plan | None
    snapshot: SafeFrameManager


@dataclass(frozen=True)
class _InterimResult:
    job: _InterimJob
    output: SafeOutput | None


class _InterimComposer:
    """Runs at most one interim composition at a time with at most one latest pending input."""

    def __init__(self, wake: Callable[[], None]):
        self._wake = wake
        self._lock = Lock()
        self._ready = Condition(self._lock)
        self._epoch = 0
        self._started_seq = 0
        self._active: _InterimJob | None = None
        self._pending: _InterimJob | None = None
        self._result: _InterimResult | None = None
        self._closed = False
        self._thread = Thread(target=self._run, name="ssg-interim", daemon=True)
        self._thread.start()

    @property
    def epoch(self) -> int:
        with self._lock:
            return self._epoch

    def submit(self, job: _InterimJob) -> None:
        with self._ready:
            if self._closed or job.epoch != self._epoch:
                return
            self._pending = job
            self._ready.notify()

    def invalidate(self) -> int:
        with self._ready:
            self._epoch += 1
            self._pending = None
            self._result = None
            return self._started_seq

    def take_result(self) -> _InterimResult | None:
        with self._lock:
            result, self._result = self._result, None
            return result

    def close(self) -> None:
        with self._ready:
            self._closed = True
            self._epoch += 1
            self._pending = None
            self._result = None
            self._ready.notify_all()

    def _run(self) -> None:
        while True:
            with self._ready:
                while not self._closed and self._pending is None:
                    self._ready.wait()
                if self._closed:
                    return
                job, self._pending = self._pending, None
                self._active = job
                if job.latest_seq > self._started_seq:
                    self._started_seq = job.latest_seq
            try:
                output = job.snapshot.interim_output(job.image, job.observed, job.plan)
            except Exception:
                _log.debug("Ara kare birleştirme başarısız (base=%s)", job.base_frame_id, exc_info=True)
                output = None
            notify = False
            with self._ready:
                self._active = None
                if not self._closed and job.epoch == self._epoch and output is not None:
                    self._result = _InterimResult(job, output)
                    notify = True
            if notify:
                self._wake()


class CaptureSession:
    """Captures the latest image and exposes approved or safely composed pixels to Qt."""

    def __init__(self, target_fps: int, ocr: OcrConfig, policy: MaskPolicy, regional: RegionalConfig | None = None,
                 *, on_request: Callable[[CaptureRequest], None] | None = None,
                 on_publish: Callable[[SessionView], None] | None = None, prewarm: bool = False):
        self._period = 1 / target_fps
        self._ocr = ocr
        self._policy = policy
        self._regional = regional
        self._smart_fields = False
        self._uia_shield = False
        self._notification_shield = False
        self._on_request = on_request
        self._on_publish = on_publish
        self._diagnostic = configured_diagnostics()
        self._prewarm = prewarm
        self._lock = Lock()
        self._wake = Event()
        self._exit = Event()
        self._generation = 0
        self._clear_generation = 0
        self._choice: SourceChoice | None = None
        self._hold: Literal["paused", "panic"] | None = None
        self._manual_source: CaptureSource | None = None
        self._manual_masks: tuple[Rectangle, ...] = ()
        self._capture_backend: Literal["mss", "dxcam", "auto"] = "mss"
        self._hwnd: int | None = None
        self._preview_hwnd: int | None = None
        self._view = SessionView()
        self._interim_generation = -1
        self._rehearsal: Rehearsal | None = None
        self._thread = Thread(target=self._run, name="ssg-capture")
        self._thread.start()

    def configure(self, choice: SourceChoice | None, *, keep_hold: bool = False) -> None:
        with self._lock:
            self._generation += 1
            self._clear_generation += 1
            self._choice = choice
            self._manual_source, self._manual_masks = None, ()
            if choice is None and not keep_hold:
                self._hold = None
            self._view = SessionView(status=self._status())
        self._wake.set()

    def _status(self) -> str:
        return self._hold or ("starting" if self._choice else "stopped")

    def suspend(self, *, blackout: bool = False) -> None:
        with self._lock:
            if self._hold == "panic" or (self._choice is None and not blackout):
                return
            self._hold = "panic" if blackout else "paused"
            self._generation += 1
            self._view = replace(self._view, status=self._hold, output=None if blackout else self._held_output(),
                                 capture_fps=0, distinct_fps=0, approved_fps=0, interim=None)
        self._wake.set()

    def resume(self) -> None:
        with self._lock:
            if self._hold is None:
                return
            self._hold = None
            self._generation += 1
            self._view = replace(self._view, status=self._status(), interim=None)
        self._wake.set()

    def set_manual_masks(self, source: CaptureSource, boxes: tuple[Rectangle, ...]) -> bool:
        regions = tuple(require_box(box, source.size) for box in boxes)
        with self._lock:
            if self._choice is None or source != self._view.source:
                return False
            self._manual_source, self._manual_masks = source, regions
            self._generation += 1
            self._view = replace(self._view, output=None, status=self._status(), approved_fps=None, interim=None)
        self._wake.set()
        return True

    def set_categories(self, categories: frozenset[Category]) -> None:
        with self._lock:
            self._replace_policy(replace(self._policy, categories=categories))
        self._wake.set()

    def set_visual_categories(self, categories: frozenset[str]) -> None:
        with self._lock:
            self._replace_policy(replace(self._policy, visual_categories=categories))
        self._wake.set()

    def set_mask_options(self, padding: int, include_invalid: bool) -> None:
        with self._lock:
            statuses = self._policy.statuses
            statuses = statuses | {Status.INVALID} if include_invalid else statuses - {Status.INVALID}
            self._replace_policy(replace(self._policy, padding=padding, statuses=statuses))
        self._wake.set()

    def _replace_policy(self, policy: MaskPolicy) -> None:
        if policy != self._policy:
            self._policy = policy
            self._view = replace(self._view, output=None, approved_fps=None, interim=None)
            self._analysis_changed()

    def set_target_fps(self, fps: int) -> None:
        if fps < 1:
            raise ValueError("Hedef FPS pozitif olmalı.")
        with self._lock:
            self._period = 1 / fps
        self._wake.set()

    def set_share_window(self, hwnd: int | None) -> None:
        with self._lock:
            self._hwnd = hwnd

    def set_preview_window(self, hwnd: int | None) -> None:
        with self._lock:
            self._preview_hwnd = hwnd

    def set_regional(self, enabled: bool) -> None:
        with self._lock:
            if self._regional is None or self._regional.enabled == enabled:
                return
            self._regional = replace(self._regional, enabled=enabled)
            self._generation += 1
            self._view = replace(self._view, output=None, status=self._status(), approved_fps=None, interim=None)
        self._wake.set()

    def set_motion(self, enabled: bool) -> None:
        with self._lock:
            if self._regional is None or self._regional.motion == enabled:
                return
            self._regional = replace(self._regional, motion=enabled)
            self._generation += 1
            self._view = replace(self._view, output=self._held_output(), status=self._status(), interim=None)
        self._wake.set()

    def set_visual(self, enabled: bool) -> None:
        with self._lock:
            if self._ocr.visual == enabled:
                return
            self._ocr = replace(self._ocr, visual=enabled)
            if enabled:
                self._view = replace(self._view, output=None, interim=None)
            self._analysis_changed()
        self._wake.set()

    def set_yolo(self, enabled: bool) -> None:
        with self._lock:
            if self._ocr.yolo == enabled:
                return
            self._ocr = replace(self._ocr, yolo=enabled)
            if enabled:
                self._view = replace(self._view, output=None, interim=None)
            self._analysis_changed()
        self._wake.set()

    def set_yolo_categories(self, categories: frozenset[str]) -> None:
        with self._lock:
            self._replace_policy(replace(self._policy, yolo_categories=categories))
        self._wake.set()

    def set_smart_fields(self, enabled: bool) -> None:
        with self._lock:
            if self._smart_fields == enabled:
                return
            self._smart_fields = enabled
            if enabled:
                self._view = replace(self._view, output=None, interim=None)
            self._analysis_changed()
        self._wake.set()

    def set_uia_shield(self, enabled: bool) -> None:
        with self._lock:
            if self._uia_shield == enabled:
                return
            self._uia_shield = enabled
            self._analysis_changed()
        self._wake.set()

    def set_notification_shield(self, enabled: bool) -> None:
        with self._lock:
            if self._notification_shield == enabled:
                return
            self._notification_shield = enabled
            self._analysis_changed()
        self._wake.set()

    def _analysis_changed(self) -> None:
        self._generation += 1
        self._view = replace(self._view, output=self._held_output(), status=self._status(), interim=None)

    def set_ocr_device(self, device: OcrDevice) -> None:
        with self._lock:
            if self._ocr.device == device:
                return
            self._ocr = replace(self._ocr, device=device)
            self._generation += 1
            self._view = replace(self._view, output=self._held_output(), status=self._status(), interim=None)
        self._wake.set()

    def set_capture_backend(self, backend: Literal["mss", "dxcam", "auto"]) -> None:
        with self._lock:
            if self._capture_backend == backend:
                return
            self._capture_backend = backend
            self._generation += 1
            self._view = replace(self._view, output=self._held_output(), status=self._status(),
                                 capture_backend=backend, interim=None)
        self._wake.set()

    def apply_profile(self, backend: Literal["mss", "dxcam", "auto"], device: OcrDevice,
                      motion: bool, visual: bool, fields: bool, regional: bool,
                      categories: frozenset[Category], *, padding: int, include_invalid: bool, fps: int,
                      visual_categories: frozenset[str] | None = None,
                      yolo: bool | None = None,
                      yolo_categories: frozenset[str] | None = None) -> None:
        if fps < 1:
            raise ValueError("Hedef FPS pozitif olmalı.")
        with self._lock:
            statuses = self._policy.statuses
            statuses = statuses | {Status.INVALID} if include_invalid else statuses - {Status.INVALID}
            policy = replace(self._policy, categories=categories, padding=padding, statuses=statuses,
                             visual_categories=self._policy.visual_categories if visual_categories is None
                             else visual_categories,
                             yolo_categories=self._policy.yolo_categories if yolo_categories is None
                             else yolo_categories)
            self._period = 1 / fps
            self._policy = policy
            self._capture_backend = backend
            self._ocr = replace(self._ocr, device=device, visual=visual,
                                yolo=self._ocr.yolo if yolo is None else yolo)
            self._smart_fields = fields
            if self._regional is not None:
                self._regional = replace(self._regional, enabled=regional, motion=motion)
            self._view = replace(self._view, output=None, approved_fps=None)
            self._analysis_changed()
        self._wake.set()

    def _held_output(self) -> SafeOutput | None:
        output = self._view.output
        if output is not None and output.frame_id is not None:
            return replace(output, state=FrameState.WAITING, pending_id=None, failure=None)
        return None

    def snapshot(self) -> SessionView:
        with self._lock:
            view = self._view
            if (view.interim is not None and (
                    self._interim_generation != self._generation
                    or self._hold is not None
                    or view.status != "running"
                    or view.output is None
                    or view.output.frame_id is None
                    or view.output.failure is not None
                    or view.output.state in (FrameState.FAILED, FrameState.STALE)
                    or view.interim.frame_id != view.output.frame_id)):
                return replace(view, interim=None)
            return view

    def arm_rehearsal(self) -> bool:
        with self._lock:
            output = self._view.output
            if self._view.status != "running" or output is None or output.frame_id is None:
                return False
            self._rehearsal = Rehearsal(self._generation, perf_counter())
            return True

    def rehearsal(self) -> Rehearsal | None:
        with self._lock:
            sample = self._rehearsal
            if sample is None or sample.publication_ms is not None or sample.interruption:
                return sample
            reason = None
            if sample.generation != self._generation:
                reason = "Oturum veya ayarlar değişti."
            elif self._view.status != "running":
                reason = "Yakalama kesildi."
            elif perf_counter() - (sample.changed_at or sample.armed_at) >= 15:
                reason = ("15 saniyede yeni kare onaylanmadı." if sample.changed_at is not None
                          else "15 saniyede piksel değişimi görülmedi.")
            if reason:
                sample = self._rehearsal = replace(sample, interruption=reason)
            return sample

    def shutdown(self) -> None:
        self.configure(None)
        self._exit.set()
        self._wake.set()

    def is_alive(self) -> bool:
        return self._thread.is_alive()

    def join(self) -> None:
        self._thread.join()

    def _publish(self, generation: int, manager: SafeFrameManager | None, status: str,
                 capture_fps: float | None = None, *, ocr_device: str = "cpu", ocr_fallback: bool = False,
                 capture_backend: str = "mss", capture_fallback: bool = False,
                 distinct_fps: float | None = None, capture_count: int = 0, distinct_count: int = 0,
                 model_state: str = "waiting", gpu_name: str | None = None,
                 source: CaptureSource | None = None, approved_fps: float | None = None,
                 interim: SafeOutput | None = None) -> bool:
        output = manager.output() if manager else None
        error = {"source": "kaynak", "capture": "yakalama", "failed": "oturum"}.get(status)
        if status == "running" and output is not None:
            error = output.failure
        if (interim is not None and (
                status != "running"
                or output is None
                or output.frame_id is None
                or output.failure is not None
                or output.state in (FrameState.FAILED, FrameState.STALE)
                or interim.frame_id != output.frame_id
                or interim.captured_at is None
                or output.captured_at is None
                or interim.captured_at <= output.captured_at
                or interim.published_at is None
                or not isinstance(interim.image, np.ndarray)
                or interim.image.dtype != np.uint8
                or interim.image.ndim != 3
                or interim.image.shape[2] != 3
                or interim.image.flags.writeable
                or not interim.image.flags.c_contiguous)):
            interim = None
        published_view = None
        with self._lock:
            if generation == self._generation and self._hold is None and not self._exit.is_set():
                last_error = error or self._view.last_error
                if output is not None and output.frame_id is not None and output.state == FrameState.PROCESSED:
                    last_error = None
                self._view = SessionView(output, capture_fps, status, last_error,
                                         ocr_device, ocr_fallback, capture_backend, capture_fallback,
                                         distinct_fps, capture_count, distinct_count, model_state, gpu_name,
                                         source, approved_fps, interim)
                self._interim_generation = generation
                published_view = self._view
                sample = self._rehearsal
                if (status == "running" and sample and sample.generation == generation and not sample.interruption
                        and sample.publication_ms is None and sample.changed_at is not None
                        and output and output.captured_at is not None and output.captured_at >= sample.changed_at
                        and output.metrics is not None):
                    times = output.metrics.times
                    self._rehearsal = replace(sample,
                                              ocr_done_ms=(times.ocr_done - sample.changed_at) * 1000
                                              if times and times.ocr_done is not None else None,
                                              publication_ms=(perf_counter() - sample.changed_at) * 1000,
                                              mask_count=output.metrics.mask_count,
                                              guarded_count=output.metrics.guarded_count)
        if published_view is not None:
            if self._on_publish is not None:
                self._on_publish(published_view)
            return True
        return False

    def _blocked(self, region: Rectangle) -> bool:
        with self._lock:
            hwnd, preview = self._hwnd, self._preview_hwnd
        try:
            return share_overlaps(hwnd, region) or (preview is not None and share_overlaps(preview, region))
        except (AttributeError, OSError):
            return True

    def _run(self) -> None:
        ocr = self._ocr
        worker = None
        staged_worker = None
        staged_ocr = None
        desktop = None
        dxcam = None
        window = None
        window_opened = 0.0
        lost_window = unsupported_window = None
        backend, fallback = "mss", False
        generation = -1
        clear_generation = -1
        frame_id = 0
        submitted_id = 0
        pending = None
        manager = None
        published_approval = None
        meter = FpsMeter()
        distinct = FpsMeter()
        approved = FpsMeter(max_gap=5)
        retry_at = 0.0
        next_capture_at = 0.0
        latest = None
        latest_seq = 0
        uia_monitor = UiaFieldMonitor()
        needs_scan = False
        monitor_region = None
        last_runtime = None
        interim = None
        interim_seq = 0
        interim_base_id = None
        interim_submitted_seq = 0
        verification = None
        verifier = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sgi-approval")
        composer = _InterimComposer(self._wake.set)

        def clear_interim(*, preserve_started: bool = False, retry_latest: bool = False, keep_displayed: bool = False) -> None:
            nonlocal interim, interim_seq, interim_base_id, interim_submitted_seq
            started_seq = composer.invalidate()
            if not keep_displayed:
                interim = None
                interim_seq = 0
                interim_base_id = None
            if retry_latest:
                interim_submitted_seq = max(0, latest_seq - 1)
            elif preserve_started:
                interim_submitted_seq = max(interim_submitted_seq, started_seq) if latest is None else started_seq
            else:
                interim_submitted_seq = latest_seq

        def poll_ocr(captured: float):
            was_gpu = getattr(worker, "device", "cpu") == "gpu"
            completed = worker.poll(frame_id, captured)
            if manager is not None and was_gpu and worker.device == "cpu":
                manager.invalidate_cache()
                clear_interim()
            return completed

        def close_capture() -> None:
            nonlocal desktop, dxcam, monitor_region, next_capture_at, window
            if window is not None:
                with suppress(Exception):
                    window.close()
                window = None
            monitor_region = None
            next_capture_at = 0.0
            if dxcam is not None:
                with suppress(Exception):  # DXGI access may already be gone.
                    dxcam.close()
                dxcam = None
            if desktop is not None:
                desktop.close()
                desktop = None

        try:
            worker = OcrWorker(ocr)
            while not self._exit.is_set():
                self._wake.clear()
                started = perf_counter()
                with self._lock:
                    requested, choice, regional, requested_ocr = self._generation, self._choice, self._regional, self._ocr
                    requested_backend = self._capture_backend
                    requested_clear = self._clear_generation
                    smart_fields = self._smart_fields
                    hold, policy, mss_period = self._hold, self._policy, self._period
                    displayed = self._view.output is not None and self._view.output.frame_id is not None
                    sample = self._rehearsal
                    pinned_source = self._manual_source if self._manual_masks else None
                if staged_worker is not None and (
                        staged_ocr != requested_ocr or (requested != generation and not displayed)):
                    staged_worker.close()
                    staged_worker = staged_ocr = None
                if ocr != requested_ocr and staged_worker is None:
                    changed_engine = replace(ocr, visual=requested_ocr.visual, yolo=requested_ocr.yolo) != requested_ocr
                    # Keep the current approved OCR stream running while RapidOCR warms.
                    if (changed_engine and requested_ocr.device == "rapid" and choice is not None
                            and hold is None and displayed and getattr(worker, "ready", False)
                            and replace(ocr, device="rapid") == requested_ocr):
                        staged_worker = OcrWorker(requested_ocr)
                        staged_ocr = requested_ocr
                    elif changed_engine:
                        worker.close()
                        worker = OcrWorker(requested_ocr)
                    else:
                        worker.config = requested_ocr
                    if staged_worker is None:
                        ocr = requested_ocr
                if requested != generation:
                    generation = requested
                    close_capture()
                    backend = ("wgc" if choice and choice.window else
                               "dxcam" if requested_backend == "auto" else requested_backend)
                    fallback = False
                    if requested_clear != clear_generation:
                        clear_generation = requested_clear
                        manager = published_approval = None
                    elif manager is not None:
                        manager.policy = policy
                        manager.regional = regional
                        manager.visual = ocr.visual
                        manager.yolo = ocr.yolo
                        manager.smart_fields = smart_fields
                        manager.restart(published_approval, visible=displayed)
                    meter = FpsMeter()
                    distinct = FpsMeter()
                    approved = FpsMeter(max_gap=5)
                    retry_at = 0.0
                    latest, needs_scan, pending = None, False, None
                    clear_interim()

                if staged_worker is not None:
                    staged_worker.prepare()
                    staged_worker.poll(frame_id, started)
                    if not staged_worker.preparing:
                        worker.close()
                        worker, ocr = staged_worker, staged_ocr
                        staged_worker = staged_ocr = None
                        if manager is not None:
                            manager.restart(published_approval, visible=displayed)
                        latest, needs_scan, pending = None, False, None
                        clear_interim()

                target = choice.window if choice is not None else None
                unavailable = None
                if target is not None:
                    unavailable = ("window_lost" if lost_window is target else
                                   "window_unsupported" if unsupported_window is target else window_state(target))
                    if window is not None and window.finished():
                        unavailable = "window_lost" if window.closed.is_set() else "window_capture"
                    if unavailable == "window_lost":
                        lost_window = target
                if unavailable:
                    with self._lock:
                        if generation == self._generation:
                            if unavailable == "window_lost":
                                self._manual_source, self._manual_masks = None, ()
                            self._view = replace(self._view, output=None, source=self._manual_source,
                                                 status=unavailable, capture_backend="wgc",
                                                 capture_fps=0, distinct_fps=0, approved_fps=0, interim=None)
                    close_capture()
                    manager = published_approval = pending = latest = None
                    needs_scan = False
                    clear_interim()
                    poll_ocr(started)
                    self._wake.wait(.1)
                    continue
                if choice is None or hold is not None:
                    clear_interim()
                    if self._prewarm and hold is None and worker.preparing:
                        worker.prepare()
                        poll_ocr(started)
                        self._publish(generation, None, "idle_preparing" if worker.preparing else "stopped",
                                      model_state=worker.model_state, gpu_name=worker.gpu_name,
                                      ocr_device="rapid" if ocr.device == "rapid" and not worker.fallback else worker.device,
                                      ocr_fallback=worker.fallback)
                    else:
                        poll_ocr(started)
                    self._wake.wait(.15 if target or worker.busy or (staged_worker is not None and staged_worker.busy) else None)
                    continue

                gpu_requested = ocr.device != "cpu"
                status, fps, unique_fps = "running", None, None
                source = None
                plan = None
                try:
                    if target is None:
                        validate = getattr(dxcam, "matches_cached_monitor", None)
                        if monitor_region is None or validate is None or not validate(monitor_region[0]):
                            monitor_region = resolve_source(choice)
                        monitor, region = monitor_region
                        source = capture_source(monitor, region, choice.number)
                    else:
                        if window is None:
                            window = WindowCapture(target)
                            window_opened = perf_counter()
                        size = window.size
                        if not size:
                            clear_interim()
                            status = "window_capture" if started - window_opened > 2 else "starting"
                            self._publish(generation, None, status, capture_backend=backend, source=pinned_source)
                            self._wake.wait(.05)
                            continue
                        bounds = (0, 0, *size)
                        source = CaptureSource(target.hwnd, bounds, bounds, window=True)
                        if pinned_source is not None and pinned_source != source:
                            # A browser may reflow content when resized. Old manual coordinates cannot follow it.
                            clear_interim()
                            self._publish(generation, None, "window_resize_mask", capture_backend=backend,
                                          source=pinned_source)
                            manager = published_approval = pending = latest = None
                            needs_scan = False
                            poll_ocr(started)
                            self._wake.wait(.1)
                            continue
                except (ImportError, RuntimeError, TypeError) as error:
                    if target is None:
                        raise
                    # The desktop backend must never substitute for a selected window.
                    close_capture()
                    manager = published_approval = pending = latest = None
                    needs_scan = False
                    clear_interim()
                    status = "window_capture"
                    if isinstance(error, (ImportError, TypeError)):
                        unsupported_window = target
                        status = "window_unsupported"
                except (ScreenShotError, OSError, ValueError):
                    status = "source"
                    close_capture()
                    with self._lock:
                        if generation == self._generation:
                            self._manual_source, self._manual_masks = None, ()
                    published_approval = None
                    clear_interim()
                    if manager is not None:
                        manager.change_source(None)
                        manager.fail("kaynak")
                else:
                    if manager is None:
                        manager = SafeFrameManager(source, policy, ocr_scale=ocr.scale,
                                                   regional=regional, visual=ocr.visual, smart_fields=smart_fields,
                                                   yolo=ocr.yolo, diagnostic=self._diagnostic)
                    if manager.source != source:
                        if target is None:
                            close_capture()
                        manager.change_source(source)
                        published_approval = None
                        meter = FpsMeter()
                        distinct = FpsMeter()
                        approved = FpsMeter(max_gap=5)
                        retry_at = 0.0
                        latest, needs_scan, pending = None, False, None
                        clear_interim()
                    with self._lock:
                        if generation == self._generation:
                            if self._manual_source != source:
                                self._manual_source, self._manual_masks = None, ()
                            manager.manual_masks = self._manual_masks
                        uia_enabled = self._uia_shield
                        notif_enabled = self._notification_shield
                        exclude_hwnds = frozenset(h for h in (self._hwnd, self._preview_hwnd) if h is not None)
                    if target is None and (uia_enabled or notif_enabled):
                        proactive: list[Rectangle] = []
                        if uia_enabled:
                            proactive.extend(
                                hit.bounds for hit in uia_monitor.focused_sensitive(
                                    source.region, exclude_hwnds=exclude_hwnds)
                            )
                        if notif_enabled:
                            proactive.extend(
                                detect_notification_boxes(
                                    source.region, source.monitor_bounds, exclude_hwnds=exclude_hwnds)
                            )
                        manager.proactive_masks = tuple(proactive)
                    else:
                        manager.proactive_masks = ()
                    if gpu_requested and worker.preparing:
                        clear_interim()
                        worker.prepare()
                        poll_ocr(started)
                        if worker.preparing:
                            held = manager if manager.approved is not None else None
                            device = "rapid" if ocr.device == "rapid" else "gpu"
                            self._publish(generation, held, "preparing", ocr_device=device, capture_backend=backend,
                                          model_state="loading" if worker.loading and worker.loading.is_set()
                                          else "preparing", source=source)
                            self._wake.wait(0.05)
                            continue
                    if target is None and self._blocked(source.region):
                        status = "blocked"
                        manager.fail("geri besleme", reset_cache=dxcam is not None)
                    else:
                        frame = None
                        observed = started
                        acquiring = started >= next_capture_at
                        if acquiring:
                            next_capture_at = started + (1 / DXCAM_TARGET_FPS if backend == "dxcam" else mss_period)
                        if acquiring and target is not None:
                            packet = window.grab(size)
                            if packet is not None:
                                frame, observed = packet
                        elif acquiring and backend == "dxcam":
                            try:
                                if dxcam is None:
                                    dxcam = DxcamCapture(monitor, region)
                                frame = dxcam.grab()
                            except Exception:
                                _log.warning("DXcam yakalama başarısız; MSS geri dönüşü yapılıyor.", exc_info=True)
                                close_capture()
                                backend, fallback, status = "mss", True, "capture"
                                manager.fail("yakalama", reset_cache=True)
                        elif acquiring:
                            try:
                                if desktop is None:
                                    desktop = MSS()
                                frame = capture_bgr(desktop, region)
                            except (ScreenShotError, OSError, cv2.error):
                                status = "capture"
                                manager.fail("yakalama")
                        if target is None and status == "running" and self._blocked(source.region):
                            status = "blocked"
                            manager.fail("geri besleme", reset_cache=dxcam is not None)
                        if status == "running":
                            captured = perf_counter()
                            if frame is not None or (acquiring and dxcam is not None and getattr(dxcam, "received", False)):
                                meter.measure(captured)
                            if frame is not None:
                                if frame.flags.owndata and frame.flags.writeable:
                                    frame.setflags(write=False)
                                frame_id += 1
                                observing = (sample is not None and sample.generation == generation
                                             and sample.changed_at is None and not sample.interruption
                                             and observed >= sample.armed_at)
                                changed_pixels = (latest is None or (backend == "dxcam" and not observing)
                                                  or _images_differ(frame, latest[0]))
                                if changed_pixels:
                                    distinct.measure(captured)
                                    if observing and latest is not None:
                                        with self._lock:
                                            if self._rehearsal is sample and self._generation == generation:
                                                self._rehearsal = replace(sample, changed_at=observed,
                                                                          capture_ms=(captured - observed) * 1000)
                                native_ticks = getattr(dxcam, "last_ticks", None)
                                # Keep the first acquisition time of unchanged pending pixels.
                                # The single pending slot is replaced as soon as the image changes.
                                if changed_pixels or regional is None or not regional.enabled:
                                    latest = frame, observed, captured, native_ticks
                                    latest_seq += 1
                                    needs_scan = True
                            fps, unique_fps = meter.rate(captured), distinct.rate(captured)
                            new_approval = False
                            if verification is not None and verification[0].done():
                                future, request, candidate, regional_scan = verification
                                verification = None
                                with self._lock:
                                    current = generation == self._generation and not self._exit.is_set()
                                if (current and request is pending and request.source == source
                                        and request.backend == backend):
                                    accepted = future.result()
                                    manager = candidate
                                    pending = None
                                    if accepted:
                                        new_approval = True
                                        if (published_approval is None
                                                or _images_differ(manager.approved.image, published_approval.image)):
                                            approved.measure(manager.approved.published_at)
                                    else:
                                        clear_interim(retry_latest=True, keep_displayed=bool(regional_scan))
                                        retry_at = captured + (0 if regional_scan else
                                                               .05 if manager.retry_pending else .20)
                                        needs_scan = latest is not None
                            completed = poll_ocr(captured)
                            if completed is not None and pending is not None:
                                with self._lock:
                                    current = pending.generation == self._generation and not self._exit.is_set()
                                matches = (current and completed.frame_id == pending.frame_id
                                           and pending.source == source and pending.backend == backend)
                                if not matches:
                                    manager.fail("OCR")
                                candidate = (manager.coverage_snapshot() if matches and verification is None
                                             and regional and regional.motion and manager.approved is not None else None)
                                if candidate is not None:
                                    future = verifier.submit(candidate.complete, completed)
                                    verification = future, pending, candidate, completed.regional
                                    future.add_done_callback(lambda _: self._wake.set())
                                elif not matches or not manager.complete(completed):
                                    # Regional rejection has already invalidated that cache. Try
                                    # a full scan next rather than waiting on the retired plan.
                                    clear_interim(retry_latest=True, keep_displayed=bool(matches and completed.regional))
                                    retry_at = captured + (0 if matches and completed.regional else
                                                           .05 if matches and manager.retry_pending else .20)
                                    needs_scan = latest is not None
                                else:
                                    new_approval = True
                                    if (approved.count == 0 or published_approval is None
                                            or _images_differ(manager.approved.image, published_approval.image)):
                                        approved.measure(manager.approved.published_at)
                                if candidate is None:
                                    pending = None
                            if new_approval:
                                clear_interim(preserve_started=True)
                                if window is not None and (window.finished() or window_state(target) is not None):
                                    continue
                                device = worker.device if gpu_requested else "cpu"
                                if ocr.device == "rapid" and device == "gpu":
                                    device = "rapid"
                                if self._publish(generation, manager, status, fps, ocr_device=device,
                                                 ocr_fallback=gpu_requested and worker.fallback,
                                                 capture_backend=backend, capture_fallback=fallback,
                                                 distinct_fps=unique_fps, capture_count=meter.count,
                                                 distinct_count=distinct.count,
                                                 model_state="switching" if staged_worker is not None
                                                 else getattr(worker, "model_state", "waiting"),
                                                 gpu_name=getattr(worker, "gpu_name", None),
                                                 source=source or (pinned_source if target else None),
                                                 approved_fps=approved.rate(perf_counter()), interim=None):
                                    published_approval = manager.approved
                                if perf_counter() >= next_capture_at:
                                    del completed, frame
                                    continue
                            if (latest is not None and pending is None
                                    and not worker.busy and not needs_scan and captured >= retry_at
                                    and manager.periodic_scan_due(captured)):
                                # DXGI emits no new frame for an unchanged desktop. Still run
                                # the configured full OCR recheck on the last captured pixels.
                                plan = manager.plan(latest[0], captured)
                                needs_scan = plan.reason == "periodic"
                            if pending is None and not worker.busy and needs_scan and captured >= retry_at:
                                with self._lock:
                                    current = generation == self._generation and not self._exit.is_set()
                                if not current:
                                    continue
                                assert latest is not None
                                image, capture_started, capture_finished, native_ticks = latest
                                if plan is None and (regional is not None or manager.retry_pending):
                                    meta = getattr(dxcam, "last_metadata", None) if dxcam is not None else None
                                    dxgi_shift = dominant_move_shift(meta) if meta is not None else None
                                    dxgi_dirty = (meta.dirty_rects if meta is not None and not meta.move_rects
                                                  and meta.dirty_rects else None)
                                    if dxgi_shift is not None:
                                        plan = manager.plan(image, shift_hint=dxgi_shift)
                                    elif dxgi_dirty is not None:
                                        plan = manager.plan(image, dirty_rects=dxgi_dirty)
                                    else:
                                        plan = manager.plan(image)
                                # A retry may reanalyze the last acquisition. Preserve its capture time.
                                ident = max(frame_id, submitted_id + 1)
                                needs_scan = bool(plan and plan.reason in ("coverage_retry_wait", "coverage_retry_exhausted"))
                                if needs_scan:
                                    retry_at = captured + .05
                                if self._diagnostic and plan and plan.reason.startswith("coverage_"):
                                    held = manager.approved
                                    self._diagnostic("retry", frame_id=ident, approved_id=held.frame_id if held else None,
                                                     approved_age_ms=round((captured-held.captured_at)*1000) if held else None,
                                                     decision=plan.reason, evidence=plan.evidence,
                                                     blocked=plan.regions == ())
                                if manager.queue(ident, capture_started, plan=plan, captured_done_at=capture_finished):
                                    submitted_id = ident
                                    if plan and plan.regions:
                                        submitted = worker.submit(ident, capture_finished, image, plan.regions, prepared=True)
                                    elif plan and plan.evidence:
                                        submitted = worker.submit(ident, capture_finished, image, evidence=plan.evidence)
                                    else:
                                        submitted = worker.submit(ident, capture_finished, image)
                                    if submitted:
                                        manager.begin(ident)
                                        frame_id = ident
                                        pending = CaptureRequest(ident, generation, source, backend, native_ticks,
                                                                 capture_started, capture_finished)
                                        future = getattr(worker, "future", None)
                                        if future is not None:
                                            future.add_done_callback(lambda _: self._wake.set())
                                        if self._on_request is not None:
                                            self._on_request(pending)
                                    else:
                                        manager.fail("OCR")
                                        clear_interim()
                                        needs_scan = True
                                        retry_at = captured + .20
                            del completed
                            del frame

                if window is not None and (window.finished() or window_state(target) is not None):
                    # Invalidation is handled before the next poll. Never publish across window loss.
                    clear_interim()
                    continue
                if status != "running":
                    if status == "blocked" and dxcam is not None:
                        close_capture()
                    latest, needs_scan, pending = None, False, None
                    clear_interim()
                    poll_ocr(perf_counter())
                    meter.frame_times.clear()
                    distinct.frame_times.clear()
                    approved.frame_times.clear()
                device = worker.device if gpu_requested else "cpu"
                if ocr.device == "rapid" and device == "gpu":
                    device = "rapid"
                if self._diagnostic:
                    runtime = (generation, status, backend, requested_ocr.device, device, worker.fallback)
                    if runtime != last_runtime:
                        self._diagnostic("engines", generation=generation, status=status, capture=backend,
                                         configured_ocr=requested_ocr.device, active_ocr=device, ocr_fallback=worker.fallback,
                                         regional=bool(regional and regional.enabled), motion=bool(regional and regional.motion))
                        last_runtime = runtime
                if status == "running" and manager is not None and source is not None:
                    ready_interim = composer.take_result()
                    if ready_interim is not None and ready_interim.output is not None and latest is not None:
                        job = ready_interim.job
                        candidate_out = ready_interim.output
                        with self._lock:
                            still_current = (generation == self._generation and self._hold is None
                                             and not self._exit.is_set())
                        base = manager.approved
                        now = perf_counter()
                        lag_ok = (latest_seq <= job.latest_seq
                                  or ((latest[1] - job.observed) <= INTERIM_MAX_LAG_S
                                      and (now - job.observed) <= INTERIM_MAX_LAG_S + 0.10))
                        forward_ok = (interim is None
                                      or (job.latest_seq > interim_seq and job.observed > interim.captured_at))
                        if (still_current and job.generation == generation and job.source == source
                                and job.backend == backend
                                and manager.interim_valid_for(job.base_frame_id, source, job.size, policy, regional)
                                and base is not None and job.observed > base.captured_at
                                and lag_ok and forward_ok
                                and candidate_out.frame_id == job.base_frame_id
                                and candidate_out.captured_at == job.observed
                                and candidate_out.published_at is not None
                                and isinstance(candidate_out.image, np.ndarray)
                                and candidate_out.image.dtype == np.uint8
                                and candidate_out.image.shape == (job.size[1], job.size[0], 3)
                                and not candidate_out.image.flags.writeable
                                and candidate_out.image.flags.c_contiguous
                                and not np.shares_memory(candidate_out.image, job.image)
                                and not np.shares_memory(candidate_out.image, job.base_raw)):
                            interim = candidate_out
                            interim_seq = job.latest_seq
                            interim_base_id = job.base_frame_id
                    if interim is not None and (
                            latest is None or interim_base_id is None
                            or not manager.interim_valid_for(interim_base_id, source, source.size, policy, regional)
                            or manager.approved is None or interim.captured_at <= manager.approved.captured_at):
                        interim = None
                        interim_seq = 0
                        interim_base_id = None
                    if latest is not None and latest_seq > interim_submitted_seq:
                        snapshot = manager.interim_snapshot()
                        if (snapshot is not None and snapshot.approved is not None
                                and snapshot.approved.raw is not None
                                and latest[1] > snapshot.approved.captured_at
                                and snapshot.approved.raw.shape == latest[0].shape
                                and source.size == (latest[0].shape[1], latest[0].shape[0])):
                            raw_frame = latest[0]
                            if raw_frame.flags.writeable or not raw_frame.flags.owndata:
                                snap_image = raw_frame.copy()
                                snap_image.setflags(write=False)
                            else:
                                snap_image = raw_frame
                            hint_plan = (plan if plan is not None and plan.shift is not None
                                         and plan.base_id == snapshot.approved.frame_id else None)
                            composer.submit(_InterimJob(
                                epoch=composer.epoch,
                                generation=generation,
                                source=source,
                                backend=backend,
                                size=source.size,
                                policy=policy,
                                regional=regional,
                                base_frame_id=snapshot.approved.frame_id,
                                base_captured_at=snapshot.approved.captured_at,
                                base_raw=snapshot.approved.raw,
                                latest_seq=latest_seq,
                                image=snap_image,
                                observed=latest[1],
                                plan=hint_plan,
                                snapshot=snapshot,
                            ))
                            interim_submitted_seq = latest_seq
                else:
                    clear_interim()
                if self._publish(generation, manager, status, fps, ocr_device=device,
                                 ocr_fallback=gpu_requested and worker.fallback, capture_backend=backend,
                                 capture_fallback=fallback, distinct_fps=unique_fps, capture_count=meter.count,
                                 distinct_count=distinct.count,
                                 model_state="switching" if staged_worker is not None else getattr(worker, "model_state", "waiting"),
                                 gpu_name=getattr(worker, "gpu_name", None), source=source or (pinned_source if target else None),
                                 approved_fps=approved.rate(perf_counter()) if status == "running" else 0,
                                 interim=interim):
                    published_approval = manager.approved if manager is not None else None
                period = 1 / DXCAM_TARGET_FPS if backend == "dxcam" else mss_period
                deadline = next_capture_at if status == "running" else started + max(0.1, period)
                self._wake.wait(max(0, deadline - perf_counter()))
        except Exception:
            _log.exception("Yakalama oturumu beklenmeyen hata ile sonlandı.")
            with self._lock:
                if not self._exit.is_set():
                    self._view = SessionView(status="failed",
                                             last_error="OCR başlatma" if worker is None else "oturum")
        finally:
            composer.close()
            verifier.shutdown(wait=False, cancel_futures=True)
            try:
                close_capture()
            finally:
                try:
                    if staged_worker is not None:
                        staged_worker.close()
                finally:
                    if worker is not None:
                        worker.close()
