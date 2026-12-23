"""Webcam privacy worker with bounded latest frames and generation checks.

YOLOE and the local identity verifier drive tracking. Optional SAM 2 refinement
runs in a separate local CUDA process. Only protected images or synthetic
selection silhouettes reach the presentation and control surfaces.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
import os
import logging
from pathlib import Path
from threading import Condition, Event, Lock, Thread
from time import perf_counter
from typing import Protocol, runtime_checkable

import cv2
import numpy as np

from camera_candidates import (HybridSam2RefreshConfig, HybridYoloSam2Tracker,
                               YoloInstancePersonTracker, YoloInstanceTrackerConfig)
from camera_sam2_process import CameraSam2Process
from camera_privacy import (
    CAMERA_PRIORITY_CLASSES,
    CameraFrameState,
    CameraMetrics,
    CameraPrivacyConfig,
    CameraPrivacySession,
    CameraYoloDetector,
    make_opaque_safe_frame,
    validate_yolo_result,
)
from change_detection import Rectangle
from face_identity import FaceIdentityVerifier
from masking import MaskStyle
from ocr import Image
from rapid_adapter import CUDA_PROVIDER
from sam2_tracker import PersonTracker, TrackerPrompt
from visual_yolo import YOLO_META, YOLO_MODEL, YoloDetector


CAMERA_PREVIEW_SIZE: tuple[int, int] = (640, 360)
CAMERA_TARGET_FPS: int = 30
CAMERA_MAX_FRAME_AGE_S: float = 0.50
CAMERA_MAX_TRACK_GAP_S: float = 0.35
SILHOUETTE_BG_COLOR: tuple[int, int, int] = (18, 18, 24)
SILHOUETTE_FILL_COLOR: tuple[int, int, int] = (92, 112, 142)
SILHOUETTE_BOX_COLOR: tuple[int, int, int] = (210, 175, 255)
SILHOUETTE_PRIORITY_COLOR: tuple[int, int, int] = (70, 75, 215)


class CameraBackendUnavailableError(RuntimeError):
    """Raised when CUDA or the local YOLOE ONNX model is unavailable for webcam privacy."""


def default_camera_privacy_config(*, protect_selected_face: bool = False) -> CameraPrivacyConfig:
    """Best 640x360 Phase 4 candidate config: QR fallback ON + opaque background & priority."""
    return CameraPrivacyConfig(
        style="solid",
        priority_style="solid",
        mask_background=True,
        priority_classes=CAMERA_PRIORITY_CLASSES,
        protect_selected_face=bool(protect_selected_face),
        fail_closed_on_bystander_overlap=True,
        require_yolo_person_confirmation=True,
        max_unconfirmed_frames=5,
        include_yolo_masks=True,
        qr_fallback=True,
        mask_dilation=4,
        priority_dilation=4,
        background_dilation=0,
        feather=0,
        opaque_color=(0, 0, 0),
    )


def real_background_camera_privacy_config(
    *,
    style: MaskStyle = "invisible",
    object_style: MaskStyle = "blur",
    protect_selected_face: bool = False,
    feather: int = 4,
    fail_closed_on_bystander_overlap: bool = False,
) -> CameraPrivacyConfig:
    """Keep real room background visible and censor only bystanders + priority objects."""
    return CameraPrivacyConfig(
        style=style,
        priority_style=None,
        bystander_style=style,
        object_style=object_style,
        mask_background=False,
        priority_classes=CAMERA_PRIORITY_CLASSES,
        protect_selected_face=bool(protect_selected_face),
        fail_closed_on_bystander_overlap=bool(fail_closed_on_bystander_overlap),
        localize_identity_hold=True,
        require_yolo_person_confirmation=True,
        max_unconfirmed_frames=5,
        include_yolo_masks=True,
        qr_fallback=True,
        mask_dilation=6,
        priority_dilation=6,
        background_dilation=0,
        bystander_hold_frames=3,
        bystander_hold_dilation=2,
        bystander_entry_dilation=6,
        bystander_velocity_dilation_max=10,
        priority_hold_frames=3,
        feather=feather if style != "solid" else 0,
        opaque_color=(0, 0, 0),
    )


def create_cuda_yolo_detector(
    model: Path = YOLO_MODEL,
    *,
    meta: Path | None = YOLO_META,
) -> YoloDetector:
    """Initialize local YOLOE ONNX strictly on CUDA using the existing `.venv-rapid` runtime."""
    if not model.is_file():
        raise CameraBackendUnavailableError(
            f"Yerel YOLOE güvenlik modeli bulunamadı ({model.name})."
        )
    try:
        detector = YoloDetector(model, meta=meta, device="cuda")
    except Exception as exc:
        raise CameraBackendUnavailableError(
            "CUDA kullanılamıyor: YOLOE GPU oturumu başlatılamadı. "
            f"Kamera önizlemesi yalnızca CUDA GPU ile çalışır ({type(exc).__name__}: {exc})."
        ) from exc

    providers = detector.session.get_providers()
    if CUDA_PROVIDER not in providers:
        raise CameraBackendUnavailableError(
            "CUDA kullanılamıyor: ONNX Runtime CUDAExecutionProvider etkin değil."
        )
    return detector


def create_camera_tracker() -> PersonTracker:
    """Keep the identity verifier and use SAM2 for selected refinements."""
    primary = YoloInstancePersonTracker(
        YoloInstanceTrackerConfig(),
        is_real_model=True,
        face_verifier=FaceIdentityVerifier(),
    )
    try:
        return HybridYoloSam2Tracker(
            CameraSam2Process(), primary=primary,
            refresh_config=HybridSam2RefreshConfig(refresh_interval=0, min_refresh_cooldown=12,
                                                 optional_refinement=True),
        )
    except Exception as error:
        logging.getLogger(__name__).warning("SAM 2 kullanılamadı (%s). YOLOE takibi sürüyor.", type(error).__name__)
        return primary


def _configure_tracker(tracker: PersonTracker, *, clear_room: bool) -> None:
    primary = tracker.primary if isinstance(tracker, HybridYoloSam2Tracker) else tracker
    if isinstance(primary, YoloInstancePersonTracker):
        primary.config = (YoloInstanceTrackerConfig(
            allow_bystander_overlap=True, verify_identity_on_overlap=True, max_frame_gap=6,
        ) if clear_room else YoloInstanceTrackerConfig())


@runtime_checkable
class CameraFrameSource(Protocol):
    """Minimal webcam device interface owned strictly by the camera worker."""

    def open(self) -> None:
        ...

    def read(self) -> tuple[bool, Image | None]:
        ...

    def close(self) -> None:
        ...


class OpenCvCameraSource:
    """Lazy OpenCV webcam source; NEVER opens hardware until `open()` is called by the worker."""

    def __init__(
        self,
        device_index: int = 0,
        size: tuple[int, int] = CAMERA_PREVIEW_SIZE,
        target_fps: int = CAMERA_TARGET_FPS,
    ) -> None:
        if type(device_index) is not int or device_index < 0:
            raise ValueError("Kamera aygıt numarası sıfır veya pozitif tam sayı olmalı.")
        self.device_index = device_index
        self.size = size
        self.target_fps = target_fps
        self._cap: cv2.VideoCapture | None = None
        self._consecutive_failures = 0
        self._reconnect_attempts = 0

    def open(self) -> None:
        if self._cap is not None:
            return
        cap = (
            cv2.VideoCapture(self.device_index, cv2.CAP_DSHOW)
            if os.name == "nt"
            else cv2.VideoCapture(self.device_index)
        )
        if not cap.isOpened() and os.name == "nt":
            cap.release()
            cap = cv2.VideoCapture(self.device_index)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Kamera #{self.device_index} açılamadı.")
        width, height = self.size
        if os.name == "nt":
            # MJPG unlocks 30 FPS on USB webcams that otherwise cap YUY2 at 10-15 FPS.
            cap.set(cv2.CAP_PROP_FOURCC, float(cv2.VideoWriter_fourcc(*"MJPG")))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
        cap.set(cv2.CAP_PROP_FPS, float(self.target_fps))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap = cap
        self._consecutive_failures = 0

    def read(self) -> tuple[bool, Image | None]:
        if self._cap is None:
            return False, None
        ok, frame = self._cap.read()
        if ok and frame is not None:
            self._consecutive_failures = 0
            self._reconnect_attempts = 0
            return True, frame
        self._consecutive_failures += 1
        if self._consecutive_failures >= 5 and self._reconnect_attempts < 3:
            self._reconnect_attempts += 1
            self.close()
            try:
                self.open()
            except Exception:
                return False, None
            if self._cap is not None:
                ok, frame = self._cap.read()
                if ok and frame is not None:
                    self._consecutive_failures = 0
                    self._reconnect_attempts = 0
                    return True, frame
        return False, None

    def close(self) -> None:
        cap = self._cap
        self._cap = None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass


@dataclass(frozen=True)
class CameraPersonCandidate:
    """Local enrollment candidate metadata (bounding rectangle + score only; never raw pixels)."""

    candidate_id: int
    bounds: Rectangle
    score: float
    frame_id: int
    generation: int


@dataclass(frozen=True)
class CameraDisplayFrame:
    """Sealed, read-only frame published to camera UI surfaces.

    `is_silhouette=True` is ONLY valid for the local control enrollment view and is
    strictly rejected by the separate presentation window.
    """

    image: Image = field(repr=False, compare=False)
    state: CameraFrameState
    generation: int
    frame_id: int | None
    captured_at: float | None
    published_at: float
    opaque: bool
    reason: str
    is_silhouette: bool = False
    metrics: CameraMetrics = field(default_factory=CameraMetrics)
    protected_labels: tuple[str, ...] = ()


@dataclass(frozen=True)
class CameraSessionView:
    """Immutable snapshot of the experimental webcam session for Qt UI rendering."""

    status: str
    generation: int
    device_index: int
    target_selected: bool
    protect_selected_face: bool
    presentation: CameraDisplayFrame
    control_preview: CameraDisplayFrame
    candidates: tuple[CameraPersonCandidate, ...] = ()
    last_error: str | None = None
    dropped_frames: int = 0
    stale_results_dropped: int = 0
    processed_frames: int = 0
    mask_background: bool = True
    censor_style: MaskStyle = "solid"
    clean_plate_coverage: float = 0.0


@dataclass(frozen=True)
class _CapturedFrame:
    seq: int
    generation: int
    captured_at: float
    image: Image = field(repr=False, compare=False)


def _normalize_frame(raw: Image, size: tuple[int, int]) -> Image | None:
    if not isinstance(raw, np.ndarray) or raw.dtype != np.uint8 or raw.ndim != 3 or raw.shape[2] != 3:
        return None
    height, width = raw.shape[:2]
    if min(width, height) <= 0:
        return None
    target_w, target_h = size
    if (width, height) == (target_w, target_h):
        return np.ascontiguousarray(raw.copy())
    interp = cv2.INTER_AREA if (width > target_w or height > target_h) else cv2.INTER_LINEAR
    resized = cv2.resize(raw, (target_w, target_h), interpolation=interp)
    return np.ascontiguousarray(resized)


def _opaque_display_frame(
    size: tuple[int, int],
    *,
    generation: int,
    reason: str,
    published_at: float,
    frame_id: int | None = None,
    captured_at: float | None = None,
    opaque_color: tuple[int, int, int] = (0, 0, 0),
    metrics: CameraMetrics | None = None,
    protected_labels: tuple[str, ...] = (),
) -> CameraDisplayFrame:
    return CameraDisplayFrame(
        image=make_opaque_safe_frame(size, opaque_color),
        state=CameraFrameState.OPAQUE_SAFE,
        generation=generation,
        frame_id=frame_id,
        captured_at=captured_at,
        published_at=published_at,
        opaque=True,
        reason=reason,
        is_silhouette=False,
        metrics=metrics or CameraMetrics(),
        protected_labels=protected_labels,
    )


def render_safe_silhouette(
    size: tuple[int, int],
    candidates: tuple[CameraPersonCandidate, ...],
    candidate_masks: tuple[np.ndarray | None, ...],
    priority_boxes: tuple[Rectangle, ...] = (),
) -> Image:
    """Build a 100% synthetic silhouette/bounding-box canvas with ZERO raw camera pixels."""
    width, height = size
    canvas = np.empty((height, width, 3), dtype=np.uint8)
    canvas[:, :] = SILHOUETTE_BG_COLOR

    for cand, mask in zip(candidates, candidate_masks, strict=True):
        x, y, w, h = cand.bounds
        if mask is not None and mask.shape == (height, width) and mask.dtype == np.bool_ and np.any(mask):
            canvas[mask] = SILHOUETTE_FILL_COLOR
        else:
            cv2.rectangle(canvas, (x, y), (x + w - 1, y + h - 1), SILHOUETTE_FILL_COLOR, -1)
        cv2.rectangle(canvas, (x, y), (x + w - 1, y + h - 1), SILHOUETTE_BOX_COLOR, 2)
        tag = f"#{cand.candidate_id} ({int(round(cand.score * 100))}%)"
        ty = max(18, y + 18)
        cv2.putText(
            canvas,
            tag,
            (min(max(4, x + 6), max(4, width - 90)), ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (245, 240, 255),
            1,
            cv2.LINE_AA,
        )

    for px, py, pw, ph in priority_boxes:
        cv2.rectangle(canvas, (px, py), (px + pw - 1, py + ph - 1), SILHOUETTE_PRIORITY_COLOR, 2)

    canvas = np.ascontiguousarray(canvas)
    canvas.setflags(write=False)
    return canvas


class CameraPrivacyWorker:
    """Fail-closed webcam privacy controller and worker.

    - Strictly opt-in: constructing the worker NEVER opens hardware or loads models.
    - Owns the webcam device inside a dedicated reader thread with a 1-slot bounded latest frame.
    - Synchronously forces opaque output and bumps `generation` on panic, stop, privacy change,
      target reset, or selection request so late in-flight results can never overwrite safe state.
    """

    def __init__(
        self,
        *,
        size: tuple[int, int] = CAMERA_PREVIEW_SIZE,
        target_fps: int = CAMERA_TARGET_FPS,
        max_frame_age_s: float = CAMERA_MAX_FRAME_AGE_S,
        max_track_gap_s: float = CAMERA_MAX_TRACK_GAP_S,
        protect_selected_face: bool = False,
        source_factory: Callable[[int, tuple[int, int], int], CameraFrameSource] | None = None,
        detector_factory: Callable[[], CameraYoloDetector] | None = None,
        tracker_factory: Callable[[], PersonTracker] | None = None,
        keep_room_visible: bool = False,
        clock: Callable[[], float] = perf_counter,
    ) -> None:
        self.size = size
        self.target_fps = target_fps
        self._max_frame_age_s = float(max_frame_age_s)
        self._max_track_gap_s = float(max_track_gap_s)
        self._source_factory = source_factory or (
            lambda idx, sz, fps: OpenCvCameraSource(idx, sz, fps)
        )
        self._detector_factory = detector_factory or create_cuda_yolo_detector
        self._tracker_factory = tracker_factory or create_camera_tracker
        self._clock = clock

        self._lock = Lock()
        self._cond = Condition(self._lock)
        self._generation = 1
        self._device_index = 0
        self._config = (real_background_camera_privacy_config(style="solid", object_style="solid", feather=0,
                                                              protect_selected_face=protect_selected_face)
                        if keep_room_visible else default_camera_privacy_config(protect_selected_face=protect_selected_face))
        self._config_dirty = False
        self._running = False
        self._panicked = False
        self._pending_prompt: TrackerPrompt | None = None
        self._reset_target_requested = False
        self._reset_clean_plate_requested = False
        self._mirror = False
        self._latest: _CapturedFrame | None = None
        self._reader_error: str | None = None
        self._dropped_frames = 0
        self._stale_results_dropped = 0
        self._processed_frames = 0
        self._run_stop: Event | None = None
        self._worker_thread: Thread | None = None

        now = self._clock()
        opaque = _opaque_display_frame(
            self.size,
            generation=self._generation,
            reason="stopped",
            published_at=now,
            opaque_color=self._config.opaque_color,
        )
        self._view = CameraSessionView(
            status="stopped",
            generation=self._generation,
            device_index=self._device_index,
            target_selected=False,
            protect_selected_face=self._config.protect_selected_face,
            presentation=opaque,
            control_preview=opaque,
            mask_background=self._config.mask_background,
            censor_style=self._config.style,
        )

    def snapshot(self) -> CameraSessionView:
        with self._lock:
            if (
                self._view.dropped_frames != self._dropped_frames
                or self._view.stale_results_dropped != self._stale_results_dropped
                or self._view.processed_frames != self._processed_frames
            ):
                self._view = replace(
                    self._view,
                    dropped_frames=self._dropped_frames,
                    stale_results_dropped=self._stale_results_dropped,
                    processed_frames=self._processed_frames,
                )
            return self._view

    def is_alive(self) -> bool:
        with self._lock:
            thread = self._worker_thread
        return thread is not None and thread.is_alive()

    def join(self, timeout: float | None = 5.0) -> None:
        with self._lock:
            thread = self._worker_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

    def _force_opaque_locked(
        self,
        *,
        status: str,
        reason: str,
        last_error: str | None = None,
        target_selected: bool = False,
        clear_candidates: bool = True,
    ) -> CameraSessionView:
        self._generation += 1
        self._latest = None
        now = self._clock()
        opaque = _opaque_display_frame(
            self.size,
            generation=self._generation,
            reason=reason,
            published_at=now,
            opaque_color=self._config.opaque_color,
        )
        self._view = CameraSessionView(
            status=status,
            generation=self._generation,
            device_index=self._device_index,
            target_selected=target_selected,
            protect_selected_face=self._config.protect_selected_face,
            presentation=opaque,
            control_preview=opaque,
            candidates=() if clear_candidates else self._view.candidates,
            last_error=last_error,
            dropped_frames=self._dropped_frames,
            stale_results_dropped=self._stale_results_dropped,
            processed_frames=self._processed_frames,
            mask_background=self._config.mask_background,
            censor_style=self._config.style,
            clean_plate_coverage=self._view.clean_plate_coverage,
        )
        self._cond.notify_all()
        return self._view

    def start(self, device_index: int | None = None) -> CameraSessionView:
        """Explicit user opt-in start. Opens CUDA YOLOE first, then camera hardware on worker."""
        prev_thread: Thread | None = None
        with self._lock:
            if device_index is not None:
                if type(device_index) is not int or device_index < 0:
                    raise ValueError("Kamera aygıt numarası negatif olamaz.")
                self._device_index = device_index
            if self._running and self._worker_thread is not None and self._worker_thread.is_alive():
                return self._view
            prev_thread = self._worker_thread
            if self._run_stop is not None:
                self._run_stop.set()
            self._cond.notify_all()

        if prev_thread is not None and prev_thread.is_alive():
            prev_thread.join(timeout=3.0)

        with self._lock:
            self._panicked = False
            self._running = True
            self._pending_prompt = None
            self._reset_target_requested = True
            self._config_dirty = False
            self._reader_error = None
            self._dropped_frames = 0
            self._stale_results_dropped = 0
            self._processed_frames = 0
            stop_event = Event()
            self._run_stop = stop_event
            view = self._force_opaque_locked(status="starting", reason="starting", last_error=None)
            run_device = self._device_index
            thread = Thread(
                target=self._run_worker,
                args=(stop_event, run_device),
                name="sgi-camera-worker",
                daemon=True,
            )
            self._worker_thread = thread
            thread.start()
            return view

    def stop(self) -> CameraSessionView:
        """Synchronously force opaque, prevent late results, and release camera hardware."""
        with self._lock:
            self._running = False
            self._panicked = False
            self._pending_prompt = None
            self._reset_target_requested = True
            if self._run_stop is not None:
                self._run_stop.set()
            return self._force_opaque_locked(status="stopped", reason="stopped", last_error=None)

    def panic(self) -> CameraSessionView:
        """Synchronously force opaque emergency blackout and reject all in-flight results."""
        with self._lock:
            self._running = False
            self._panicked = True
            self._pending_prompt = None
            self._reset_target_requested = True
            if self._run_stop is not None:
                self._run_stop.set()
            return self._force_opaque_locked(status="panic", reason="panic", last_error=None)

    def request_shutdown(self) -> None:
        self.stop()

    def shutdown(self, timeout: float = 3.0) -> None:
        self.stop()
        self.join(timeout=timeout)

    def set_device_index(self, device_index: int) -> CameraSessionView:
        if type(device_index) is not int or device_index < 0:
            raise ValueError("Kamera aygıt numarası negatif olamaz.")
        with self._lock:
            if device_index == self._device_index:
                return self._view
            self._device_index = device_index
            was_running = self._running
            if not was_running:
                self._view = replace(self._view, device_index=device_index)
                return self._view
        self.stop()
        self.join(timeout=3.0)
        return self.start(device_index=device_index)

    def set_protect_selected_face(self, enabled: bool) -> CameraSessionView:
        """Privacy setting change: synchronously force opaque and reject late results."""
        flag = bool(enabled)
        with self._lock:
            if self._config.protect_selected_face == flag:
                return self._view
            self._config = replace(self._config, protect_selected_face=flag)
            self._config_dirty = True
            self._pending_prompt = None
            status = self._view.status
            if not self._running:
                return self._force_opaque_locked(
                    status=status,
                    reason="privacy_changed",
                    last_error=self._view.last_error,
                    target_selected=False,
                )
            return self._force_opaque_locked(
                status="running",
                reason="privacy_changed",
                last_error=None,
                target_selected=self._view.target_selected,
                clear_candidates=False,
            )

    def set_privacy_options(
        self,
        *,
        mask_background: bool | None = None,
        style: MaskStyle | None = None,
    ) -> CameraSessionView:
        """Switch censoring mode/style synchronously forcing opaque until re-verified."""
        with self._lock:
            target_bg = self._config.mask_background if mask_background is None else bool(mask_background)
            target_style: MaskStyle = self._config.style if style is None else style
            if target_bg and target_style == "invisible":
                target_style = "blur" if style is None else "solid"
            if target_bg:
                new_cfg = replace(
                    default_camera_privacy_config(protect_selected_face=self._config.protect_selected_face),
                    style=target_style,
                    priority_style="solid",
                    bystander_style=None,
                    object_style=None,
                    feather=0 if target_style == "solid" else 4,
                )
            else:
                new_cfg = real_background_camera_privacy_config(
                    style=target_style,
                    object_style="blur" if target_style == "invisible" else target_style,
                    protect_selected_face=self._config.protect_selected_face,
                    feather=4 if target_style in ("invisible", "blur") else 0,
                )
            if new_cfg == self._config:
                return self._view
            self._config = new_cfg
            self._config_dirty = True
            self._pending_prompt = None
            status = self._view.status
            if not self._running:
                return self._force_opaque_locked(
                    status=status,
                    reason="privacy_changed",
                    last_error=self._view.last_error,
                    target_selected=False,
                )
            return self._force_opaque_locked(
                status="running",
                reason="privacy_changed",
                last_error=None,
                target_selected=self._view.target_selected,
                clear_candidates=False,
            )

    def reset_clean_plate(self) -> None:
        with self._lock:
            self._reset_clean_plate_requested = True
            self._cond.notify_all()

    def set_mirror(self, enabled: bool) -> None:
        with self._lock:
            new_val = bool(enabled)
            if self._mirror != new_val:
                self._mirror = new_val
                self._reset_clean_plate_requested = True
                self._cond.notify_all()

    def reset_target(self) -> CameraSessionView:
        """Synchronously clear enrolled target and force opaque until user selects again."""
        with self._lock:
            self._pending_prompt = None
            self._reset_target_requested = True
            status = "running" if self._running else self._view.status
            return self._force_opaque_locked(
                status=status,
                reason="target_reset",
                last_error=None if self._running else self._view.last_error,
                target_selected=False,
                clear_candidates=True,
            )

    def select_target(self, prompt: TrackerPrompt) -> CameraSessionView:
        """Enroll target on the next fresh frame; synchronously forces opaque until confirmed."""
        if not isinstance(prompt, TrackerPrompt):
            raise ValueError("Geçersiz hedef seçimi.")
        prompt.validate_for_size(self.size)
        with self._lock:
            if not self._running or self._panicked:
                return self._view
            self._pending_prompt = prompt
            self._reset_target_requested = True
            return self._force_opaque_locked(
                status="running",
                reason="target_selecting",
                last_error=None,
                target_selected=False,
                clear_candidates=False,
            )

    def select_candidate(self, candidate_id: int) -> CameraSessionView | None:
        """Select a person candidate from the current explicit bounding-rectangle list."""
        with self._lock:
            if not self._running or self._panicked:
                return None
            match = next(
                (cand for cand in self._view.candidates if cand.candidate_id == candidate_id),
                None,
            )
            if match is None or match.generation != self._generation:
                return None
            bounds = match.bounds
        return self.select_target(TrackerPrompt(box=bounds))

    def select_candidate_at(self, x: int, y: int) -> CameraSessionView | None:
        """Select the unique candidate containing point (x, y); refuse ambiguous overlaps."""
        with self._lock:
            if not self._running or self._panicked:
                return None
            matches = [
                cand
                for cand in self._view.candidates
                if cand.generation == self._generation
                and cand.bounds[0] <= x < cand.bounds[0] + cand.bounds[2]
                and cand.bounds[1] <= y < cand.bounds[1] + cand.bounds[3]
            ]
            if len(matches) != 1:
                return None
            bounds = matches[0].bounds
        return self.select_target(TrackerPrompt(box=bounds))

    def _device_reader_loop(
        self,
        source: CameraFrameSource,
        stop_event: Event,
        opened_event: Event,
        open_error_holder: list[str],
    ) -> None:
        seq = 0
        try:
            source.open()
        except Exception as exc:
            open_error_holder.append(f"Kamera aygıtı açılamadı: {exc}")
            opened_event.set()
            with self._lock:
                self._reader_error = open_error_holder[0]
                self._cond.notify_all()
            return

        opened_event.set()
        try:
            while not stop_event.is_set():
                try:
                    ok, raw = source.read()
                except Exception as exc:
                    with self._lock:
                        self._reader_error = f"Kamera okuma hatası: {exc}"
                        self._cond.notify_all()
                    break

                if stop_event.is_set():
                    break

                if ok and raw is None:
                    # Non-fatal poll timeout / no new frame ready yet.
                    continue

                if not ok or raw is None:
                    with self._lock:
                        self._reader_error = "Kamera akışı kesildi veya kare okunamadı."
                        self._cond.notify_all()
                    break

                normalized = _normalize_frame(raw, self.size)
                if normalized is None:
                    with self._lock:
                        self._reader_error = "Kamera geçersiz kare biçimi döndürdü."
                        self._cond.notify_all()
                    break
                if self._mirror:
                    normalized = cv2.flip(normalized, 1)

                seq += 1
                captured_at = self._clock()
                with self._lock:
                    if stop_event.is_set() or not self._running or self._panicked:
                        break
                    if self._latest is not None:
                        self._dropped_frames += 1
                    self._latest = _CapturedFrame(
                        seq=seq,
                        generation=self._generation,
                        captured_at=captured_at,
                        image=normalized,
                    )
                    self._cond.notify_all()
        finally:
            try:
                source.close()
            except Exception:
                pass

    def _publish_error(self, stop_event: Event, *, reason: str, message: str) -> None:
        stop_event.set()
        with self._lock:
            if self._panicked or not self._running:
                return
            self._running = False
            self._pending_prompt = None
            self._reset_target_requested = True
            self._force_opaque_locked(
                status="error",
                reason=reason,
                last_error=message,
                target_selected=False,
                clear_candidates=True,
            )

    def _run_worker(self, stop_event: Event, device_index: int) -> None:
        # Step 1: Initialize CUDA YOLOE detector BEFORE opening any webcam hardware.
        try:
            detector = self._detector_factory()
        except CameraBackendUnavailableError as exc:
            self._publish_error(stop_event, reason="cuda_unavailable", message=str(exc))
            return
        except Exception as exc:
            self._publish_error(
                stop_event,
                reason="cuda_unavailable",
                message=f"CUDA / YOLOE başlatılamadı: {type(exc).__name__}: {exc}",
            )
            return

        try:
            tracker = self._tracker_factory()
        except Exception as exc:
            self._publish_error(
                stop_event,
                reason="tracker_init_error",
                message=f"Takipçi başlatılamadı: {type(exc).__name__}: {exc}",
            )
            return

        if stop_event.is_set():
            if isinstance(tracker, HybridYoloSam2Tracker):
                tracker.close()
            return

        with self._lock:
            initial_config = self._config
            self._config_dirty = False
            self._reset_target_requested = False

        _configure_tracker(tracker, clear_room=not initial_config.mask_background)
        session = CameraPrivacySession(self.size, detector, tracker, initial_config)

        # Step 2: Start device-owning reader thread.
        try:
            source = self._source_factory(device_index, self.size, self.target_fps)
        except Exception:
            if isinstance(tracker, HybridYoloSam2Tracker):
                tracker.close()
            raise
        opened_event = Event()
        open_error_holder: list[str] = []
        reader = Thread(
            target=self._device_reader_loop,
            args=(source, stop_event, opened_event, open_error_holder),
            name="sgi-camera-reader",
            daemon=True,
        )
        reader.start()

        try:
            while not opened_event.wait(timeout=0.05):
                if stop_event.is_set():
                    return
            if open_error_holder:
                self._publish_error(
                    stop_event,
                    reason="device_open_error",
                    message=open_error_holder[0],
                )
                return

            with self._lock:
                if not stop_event.is_set() and self._running and not self._panicked:
                    now = self._clock()
                    opaque = _opaque_display_frame(
                        self.size,
                        generation=self._generation,
                        reason="target_uninitialized",
                        published_at=now,
                        opaque_color=self._config.opaque_color,
                    )
                    self._view = CameraSessionView(
                        status="running",
                        generation=self._generation,
                        device_index=self._device_index,
                        target_selected=False,
                        protect_selected_face=self._config.protect_selected_face,
                        presentation=opaque,
                        control_preview=opaque,
                        candidates=(),
                        last_error=None,
                        dropped_frames=self._dropped_frames,
                        stale_results_dropped=self._stale_results_dropped,
                        processed_frames=self._processed_frames,
                        mask_background=self._config.mask_background,
                        censor_style=self._config.style,
                    )

            process_frame_id = 0
            last_confirmed_captured_at: float | None = None

            while not stop_event.is_set():
                with self._lock:
                    while (
                        not stop_event.is_set()
                        and self._running
                        and not self._panicked
                        and self._latest is None
                        and self._reader_error is None
                    ):
                        self._cond.wait(timeout=0.05)

                    if stop_event.is_set() or not self._running or self._panicked:
                        break

                    if self._reader_error is not None:
                        err_msg = self._reader_error
                        self._reader_error = None
                        self._running = False
                        self._pending_prompt = None
                        self._force_opaque_locked(
                            status="error",
                            reason="capture_error",
                            last_error=err_msg,
                            target_selected=False,
                            clear_candidates=True,
                        )
                        stop_event.set()
                        break

                    captured = self._latest
                    self._latest = None
                    if captured is None:
                        continue

                    work_gen = self._generation
                    prompt = self._pending_prompt
                    self._pending_prompt = None
                    need_reset = self._reset_target_requested
                    self._reset_target_requested = False
                    need_plate_reset = self._reset_clean_plate_requested
                    self._reset_clean_plate_requested = False
                    config_dirty = self._config_dirty
                    self._config_dirty = False
                    work_config = self._config

                if config_dirty:
                    session.set_config(work_config)
                    _configure_tracker(tracker, clear_room=not work_config.mask_background)
                if need_plate_reset:
                    session.reset_clean_plate()
                if need_reset:
                    session.reset_target()
                    last_confirmed_captured_at = None

                # Reject frames from superseded generations immediately.
                if captured.generation != work_gen:
                    with self._lock:
                        self._stale_results_dropped += 1
                    continue

                # Timestamp freshness check BEFORE inference.
                age_before = self._clock() - captured.captured_at
                if age_before < 0.0 or age_before > self._max_frame_age_s:
                    preserve_target = work_config.localize_identity_hold and session.target_selected
                    if not preserve_target:
                        session.reset_target()
                        last_confirmed_captured_at = None
                    self._commit_stale_frame(work_gen, captured.captured_at, work_config.opaque_color,
                                             preserve_target=preserve_target)
                    continue

                # Wall-clock continuity guard while tracking (prevents slow-stall person swaps).
                can_biometric_reid = (
                    not work_config.mask_background
                    and bool(getattr(tracker, "face_enrolled", False))
                )
                if (
                    prompt is None
                    and session.target_selected
                    and last_confirmed_captured_at is not None
                    and (captured.captured_at - last_confirmed_captured_at) > self._max_track_gap_s
                    and not (can_biometric_reid or work_config.localize_identity_hold)
                ):
                    session.reset_target()
                    last_confirmed_captured_at = None

                process_frame_id += 1
                if prompt is not None:
                    self._process_enrolled_or_select(
                        session,
                        process_frame_id,
                        captured,
                        work_gen,
                        work_config,
                        prompt=prompt,
                    )
                    if session.target_selected:
                        last_confirmed_captured_at = captured.captured_at
                    else:
                        last_confirmed_captured_at = None
                elif session.target_selected:
                    confirmed = self._process_enrolled_or_select(
                        session,
                        process_frame_id,
                        captured,
                        work_gen,
                        work_config,
                        prompt=None,
                    )
                    if confirmed:
                        last_confirmed_captured_at = captured.captured_at
                    elif not session.target_selected:
                        last_confirmed_captured_at = None
                else:
                    self._process_candidate_scan(
                        detector,
                        tracker,
                        process_frame_id,
                        captured,
                        work_gen,
                        work_config,
                    )
        finally:
            stop_event.set()
            with self._lock:
                self._cond.notify_all()
            reader.join(timeout=3.0)
            if isinstance(tracker, HybridYoloSam2Tracker):
                tracker.close()

    def _commit_stale_frame(
        self,
        work_gen: int,
        captured_at: float,
        opaque_color: tuple[int, int, int],
        *,
        preserve_target: bool = False,
    ) -> None:
        with self._lock:
            self._stale_results_dropped += 1
            if self._generation != work_gen or self._panicked or not self._running:
                return
            now = self._clock()
            previous = self._view.presentation
            if (preserve_target and previous.generation == work_gen and previous.captured_at is not None
                    and not previous.opaque and 0 <= now - previous.captured_at <= self._max_frame_age_s + .25):
                self._view = replace(self._view, stale_results_dropped=self._stale_results_dropped)
                return
            opaque = _opaque_display_frame(
                self.size,
                generation=work_gen,
                reason="stale_frame",
                published_at=now,
                captured_at=captured_at,
                opaque_color=opaque_color,
            )
            self._view = CameraSessionView(
                status="running",
                generation=work_gen,
                device_index=self._device_index,
                target_selected=preserve_target,
                protect_selected_face=self._config.protect_selected_face,
                presentation=opaque,
                control_preview=opaque,
                candidates=(),
                last_error=None,
                dropped_frames=self._dropped_frames,
                stale_results_dropped=self._stale_results_dropped,
                processed_frames=self._processed_frames,
                mask_background=self._config.mask_background,
                censor_style=self._config.style,
            )

    def _process_candidate_scan(
        self,
        detector: CameraYoloDetector,
        tracker: PersonTracker,
        frame_id: int,
        captured: _CapturedFrame,
        work_gen: int,
        work_config: CameraPrivacyConfig,
    ) -> None:
        started = perf_counter()
        try:
            yolo_res = detector.scan(
                frame_id,
                captured.image,
                include_masks=work_config.include_yolo_masks,
                qr_fallback=work_config.qr_fallback,
            )
        except Exception:
            yolo_ms = (perf_counter() - started) * 1000.0
            self._commit_opaque_result(
                work_gen,
                frame_id,
                captured.captured_at,
                "yolo_error",
                work_config.opaque_color,
                CameraMetrics(yolo_ms=yolo_ms, total_ms=yolo_ms),
                target_selected=False,
            )
            return

        yolo_ms = (perf_counter() - started) * 1000.0
        ok, reason = validate_yolo_result(yolo_res, expected_frame_id=frame_id, expected_size=self.size)
        if not ok:
            self._commit_opaque_result(
                work_gen,
                frame_id,
                captured.captured_at,
                reason or "yolo_invalid",
                work_config.opaque_color,
                CameraMetrics(yolo_ms=yolo_ms, total_ms=yolo_ms),
                target_selected=False,
            )
            return

        min_score = getattr(getattr(tracker, "config", None), "min_score", 0.40)
        person_hits = sorted(
            (hit for hit in yolo_res.hits if hit.label == "person" and hit.score >= min_score),
            key=lambda h: (h.bounds[0], h.bounds[1], -h.score),
        )
        priority_boxes = tuple(
            hit.bounds for hit in yolo_res.hits if hit.label in work_config.priority_classes
        )
        candidates = tuple(
            CameraPersonCandidate(
                candidate_id=idx,
                bounds=hit.bounds,
                score=float(hit.score),
                frame_id=frame_id,
                generation=work_gen,
            )
            for idx, hit in enumerate(person_hits, start=1)
        )
        candidate_masks = tuple(hit.mask for hit in person_hits)
        silhouette = render_safe_silhouette(self.size, candidates, candidate_masks, priority_boxes)

        now = self._clock()
        age_after = now - captured.captured_at
        if age_after < 0.0 or age_after > self._max_frame_age_s:
            self._commit_stale_frame(work_gen, captured.captured_at, work_config.opaque_color)
            return

        metrics = CameraMetrics(
            yolo_ms=yolo_ms,
            total_ms=(perf_counter() - started) * 1000.0,
            masked_ratio=1.0,
            priority_hit_count=len(priority_boxes),
            bystander_count=len(candidates),
            tracker_backend=str(getattr(tracker, "backend_name", type(tracker).__name__)),
            tracker_real_model=bool(getattr(tracker, "is_real_model", False)),
            yolo_real_model=bool(getattr(detector, "is_real_model", isinstance(detector, YoloDetector))),
        )
        presentation_opaque = _opaque_display_frame(
            self.size,
            generation=work_gen,
            reason="target_uninitialized",
            published_at=now,
            frame_id=frame_id,
            captured_at=captured.captured_at,
            opaque_color=work_config.opaque_color,
            metrics=metrics,
        )
        control_silhouette = CameraDisplayFrame(
            image=silhouette,
            state=CameraFrameState.OPAQUE_SAFE,
            generation=work_gen,
            frame_id=frame_id,
            captured_at=captured.captured_at,
            published_at=now,
            opaque=True,
            reason="target_uninitialized",
            is_silhouette=True,
            metrics=metrics,
        )

        with self._lock:
            if self._generation != work_gen or self._panicked or not self._running:
                self._stale_results_dropped += 1
                return
            self._processed_frames += 1
            self._view = CameraSessionView(
                status="running",
                generation=work_gen,
                device_index=self._device_index,
                target_selected=False,
                protect_selected_face=self._config.protect_selected_face,
                presentation=presentation_opaque,
                control_preview=control_silhouette,
                candidates=candidates,
                last_error=None,
                dropped_frames=self._dropped_frames,
                stale_results_dropped=self._stale_results_dropped,
                processed_frames=self._processed_frames,
                mask_background=self._config.mask_background,
                censor_style=self._config.style,
            )

    def _process_enrolled_or_select(
        self,
        session: CameraPrivacySession,
        frame_id: int,
        captured: _CapturedFrame,
        work_gen: int,
        work_config: CameraPrivacyConfig,
        *,
        prompt: TrackerPrompt | None,
    ) -> bool:
        if prompt is not None:
            out = session.select_target(frame_id, captured.image, prompt)
        else:
            out = session.process_frame(frame_id, captured.image)

        now = self._clock()
        age_after = now - captured.captured_at
        if age_after < 0.0 or age_after > self._max_frame_age_s:
            preserve_target = work_config.localize_identity_hold and prompt is None and session.target_selected
            if not preserve_target:
                session.reset_target()
            self._commit_stale_frame(work_gen, captured.captured_at, work_config.opaque_color,
                                     preserve_target=preserve_target)
            return False

        display = CameraDisplayFrame(
            image=out.image,
            state=out.state,
            generation=work_gen,
            frame_id=out.frame_id,
            captured_at=captured.captured_at,
            published_at=now,
            opaque=out.opaque,
            reason=out.reason,
            is_silhouette=False,
            metrics=out.metrics,
            protected_labels=out.protected_labels,
        )

        with self._lock:
            # Critical race guard: discard late results if panic/stop/privacy/selection bumped generation.
            if self._generation != work_gen or self._panicked or not self._running:
                self._stale_results_dropped += 1
                return False
            self._processed_frames += 1
            self._view = CameraSessionView(
                status="running",
                generation=work_gen,
                device_index=self._device_index,
                target_selected=session.target_selected,
                protect_selected_face=self._config.protect_selected_face,
                presentation=display,
                control_preview=display,
                candidates=(),
                last_error=None,
                dropped_frames=self._dropped_frames,
                stale_results_dropped=self._stale_results_dropped,
                processed_frames=self._processed_frames,
                mask_background=self._config.mask_background,
                censor_style=self._config.style,
                clean_plate_coverage=out.metrics.clean_plate_coverage,
            )
            return not out.opaque and out.reason != "identity_hold"

    def _commit_opaque_result(
        self,
        work_gen: int,
        frame_id: int,
        captured_at: float,
        reason: str,
        opaque_color: tuple[int, int, int],
        metrics: CameraMetrics,
        *,
        target_selected: bool,
    ) -> None:
        now = self._clock()
        opaque = _opaque_display_frame(
            self.size,
            generation=work_gen,
            reason=reason,
            published_at=now,
            frame_id=frame_id,
            captured_at=captured_at,
            opaque_color=opaque_color,
            metrics=metrics,
        )
        with self._lock:
            if self._generation != work_gen or self._panicked or not self._running:
                self._stale_results_dropped += 1
                return
            self._processed_frames += 1
            self._view = CameraSessionView(
                status="running",
                generation=work_gen,
                device_index=self._device_index,
                target_selected=target_selected,
                protect_selected_face=self._config.protect_selected_face,
                presentation=opaque,
                control_preview=opaque,
                candidates=(),
                last_error=None,
                dropped_frames=self._dropped_frames,
                stale_results_dropped=self._stale_results_dropped,
                processed_frames=self._processed_frames,
                mask_background=self._config.mask_background,
                censor_style=self._config.style,
            )
