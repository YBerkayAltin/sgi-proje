"""Optional, lazy-loaded, fail-closed virtual camera output adapter for Phase 4.

Platform & API reference (verified against official `letmaik/pyvirtualcam` docs):
- `pyvirtualcam` is an OPTIONAL runtime dependency imported lazily only when the user
  explicitly enables virtual camera output; constructing this adapter or importing this
  module NEVER imports `pyvirtualcam` or opens any virtual camera driver/device.
- `pyvirtualcam.Camera(width, height, fps, *, fmt=PixelFormat.BGR, device=None, backend=None)`
  accepts C-contiguous `uint8` `(height, width, 3)` BGR NumPy arrays via `cam.send(frame)`
  and releases resources via `cam.close()`.
- Platform backend notes:
  - Windows: OBS Studio (v28+) built-in OBS Virtual Camera (`backend="obs"`, single instance;
    cannot simultaneously feed OBS Virtual Camera and capture it inside OBS) or Unity Capture
    (`backend="unitycapture"`).
  - macOS: OBS Virtual Camera (`obs`, requires one-time OBS Virtual Camera start/stop setup).
  - Linux: `v4l2loopback` kernel module.
- Real Meet/Zoom/OBS verification is NOT claimed by this module or its tests.

Safety invariants:
- Default OFF (strictly user opt-in).
- Accepts ONLY sealed, read-only, C-contiguous, fresh, approved `CameraDisplayFrame` outputs
  from the separate camera presentation/sharing channel (NEVER raw frames, enrollment
  silhouettes, or control-preview buffers).
- Initial open immediately sends an opaque black `(0, 0, 0)` frame.
- Monotonic TTL: if no new approved frame arrives within `frame_ttl_s`, output reverts to
  opaque black automatically.
- Anti-replay: after tracking loss, generation change, panic, stop, TTL expiry, or driver
  error, old/stale frames can NEVER be re-sent.
- Thread-safe I/O serialization: `stop()` / `close()` and `force_black()` cannot race with
  delayed `submit()` calls to emit frames after close or overwrite blackout.
- Honest driver/error fallback limitation: if the underlying OS/virtual camera driver raises
  during `send()` or during the final blackout send before `close()`, the adapter disables
  output, refuses further sends, attempts `close()`, and reports `blackout_confirmed_on_close=False`
  because it cannot force a failing OS driver to overwrite its last shared-memory buffer.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import importlib
from math import isfinite
from operator import index
from threading import Lock
from time import perf_counter
from typing import Protocol, runtime_checkable

import numpy as np

from camera_privacy import CameraFrameState, make_opaque_safe_frame
from camera_session import (
    CAMERA_MAX_FRAME_AGE_S,
    CAMERA_PREVIEW_SIZE,
    CAMERA_TARGET_FPS,
    CameraDisplayFrame,
)
from ocr import Image


VIRTUAL_CAMERA_DEFAULT_TTL_S: float = CAMERA_MAX_FRAME_AGE_S
VIRTUAL_CAMERA_MAX_FRAME_AGE_S: float = CAMERA_MAX_FRAME_AGE_S


class VirtualCameraUnavailableError(RuntimeError):
    """Raised when optional `pyvirtualcam` or an OS virtual camera driver is unavailable."""


@runtime_checkable
class VirtualCameraSink(Protocol):
    """Minimal virtual camera sink contract (real lazy `pyvirtualcam` wrapper or fake test sink)."""

    @property
    def device(self) -> str | None:
        ...

    @property
    def backend(self) -> str | None:
        ...

    def open(self) -> None:
        ...

    def send(self, frame: Image) -> None:
        ...

    def close(self) -> None:
        ...


class PyVirtualCamSink:
    """Lazy `pyvirtualcam` sink; imports `pyvirtualcam` and opens the driver ONLY in `open()`."""

    def __init__(
        self,
        size: tuple[int, int] = CAMERA_PREVIEW_SIZE,
        fps: int = CAMERA_TARGET_FPS,
        *,
        device: str | None = None,
        backend: str | None = None,
    ) -> None:
        width, height = _validate_size(size)
        if isinstance(fps, (bool, np.bool_)) or not isfinite(float(fps)) or float(fps) <= 0.0:
            raise ValueError("Sanal kamera FPS pozitif olmalı.")
        self.size = (width, height)
        self.fps = float(fps)
        self._requested_device = device
        self._requested_backend = backend
        self._cam = None
        self._device: str | None = None
        self._backend: str | None = None

    @property
    def device(self) -> str | None:
        return self._device

    @property
    def backend(self) -> str | None:
        return self._backend

    def open(self) -> None:
        if self._cam is not None:
            return
        try:
            pyvirtualcam = importlib.import_module("pyvirtualcam")
        except (ModuleNotFoundError, ImportError) as exc:
            raise VirtualCameraUnavailableError(
                "Sanal kamera paketi (pyvirtualcam) kurulu değil. Normal önizleme çalışmaya devam eder; "
                "isteğe bağlı sanal kamera çıkışı için pyvirtualcam ve bir sanal kamera sürücüsü "
                "(Windows: OBS Virtual Camera v28+ veya Unity Capture; Linux: v4l2loopback) gerekir."
            ) from exc

        pixel_format = getattr(pyvirtualcam, "PixelFormat", None)
        bgr_fmt = getattr(pixel_format, "BGR", None)
        camera_cls = getattr(pyvirtualcam, "Camera", None)
        if camera_cls is None or bgr_fmt is None:
            raise VirtualCameraUnavailableError(
                "pyvirtualcam API beklenen Camera / PixelFormat.BGR arayüzünü sağlamıyor."
            )

        width, height = self.size
        kwargs: dict[str, object] = {
            "width": width,
            "height": height,
            "fps": self.fps,
            "fmt": bgr_fmt,
        }
        if self._requested_device is not None:
            kwargs["device"] = self._requested_device
        if self._requested_backend is not None:
            kwargs["backend"] = self._requested_backend

        try:
            cam = camera_cls(**kwargs)
        except Exception as exc:
            raise VirtualCameraUnavailableError(
                "Sanal kamera aygıtı veya sürücüsü bulunamadı/açılamadı "
                "(Windows: OBS Virtual Camera v28+ veya Unity Capture; Linux: v4l2loopback). "
                f"Normal önizleme sürer ({type(exc).__name__}: {exc})."
            ) from exc

        self._cam = cam
        dev = getattr(cam, "device", None)
        back = getattr(cam, "backend", None)
        self._device = str(dev) if dev is not None else self._requested_device
        self._backend = str(back) if back is not None else self._requested_backend

    def send(self, frame: Image) -> None:
        if self._cam is None:
            raise RuntimeError("Sanal kamera aygıtı açık değil.")
        width, height = self.size
        if (
            not isinstance(frame, np.ndarray)
            or frame.dtype != np.uint8
            or frame.shape != (height, width, 3)
            or not frame.flags.c_contiguous
        ):
            raise ValueError("Sanal kamera yalnızca contiguous uint8 BGR kare kabul eder.")
        self._cam.send(frame)

    def close(self) -> None:
        cam = self._cam
        self._cam = None
        self._device = None
        self._backend = None
        if cam is not None:
            cam.close()


@dataclass(frozen=True)
class VirtualCameraView:
    """Immutable status snapshot of the optional virtual camera adapter."""

    enabled: bool
    status: str
    showing_black: bool
    reason: str
    device: str | None = None
    backend: str | None = None
    last_error: str | None = None
    min_generation: int = 0
    last_sent_generation: int | None = None
    last_sent_frame_id: int | None = None
    protected_frames_sent: int = 0
    black_frames_sent: int = 0
    rejected_frames: int = 0
    ttl_expirations: int = 0
    blackout_confirmed_on_close: bool = True


def _validate_size(size: tuple[int, int]) -> tuple[int, int]:
    if len(size) != 2 or any(isinstance(v, (bool, np.bool_)) for v in size):
        raise ValueError("Sanal kamera boyutu (genişlik, yükseklik) tam sayı çifti olmalı.")
    width, height = index(size[0]), index(size[1])
    if min(width, height) <= 0:
        raise ValueError("Sanal kamera boyutu pozitif olmalı.")
    return width, height


def _is_valid_finite_time(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, (bool, np.bool_)) and isfinite(float(value))


class CameraVirtualOutput:
    """Fail-closed optional virtual camera output adapter for the separate camera sharing channel.

    Locking invariant:
    - `_io_lock` serializes all sink I/O (`open`, `send`, `close`).
    - `_state_lock` protects state/watermarks/epochs.
    - Lock order is strictly `_io_lock` -> `_state_lock` (never acquire `_io_lock` while
      holding `_state_lock`).
    """

    def __init__(
        self,
        *,
        size: tuple[int, int] = CAMERA_PREVIEW_SIZE,
        target_fps: int = CAMERA_TARGET_FPS,
        frame_ttl_s: float = VIRTUAL_CAMERA_DEFAULT_TTL_S,
        max_frame_age_s: float = VIRTUAL_CAMERA_MAX_FRAME_AGE_S,
        sink_factory: Callable[[tuple[int, int], int], VirtualCameraSink] | None = None,
        clock: Callable[[], float] = perf_counter,
        _pre_io_hook: Callable[[str], None] | None = None,
    ) -> None:
        self.size = _validate_size(size)
        if type(target_fps) is not int or target_fps <= 0:
            raise ValueError("Sanal kamera hedef FPS pozitif tam sayı olmalı.")
        if not _is_valid_finite_time(frame_ttl_s) or float(frame_ttl_s) <= 0.0:
            raise ValueError("Sanal kamera kare TTL süresi pozitif olmalı.")
        if not _is_valid_finite_time(max_frame_age_s) or float(max_frame_age_s) <= 0.0:
            raise ValueError("Sanal kamera maksimum kare yaşı pozitif olmalı.")
        self.target_fps = target_fps
        self._frame_ttl_s = float(frame_ttl_s)
        self._max_frame_age_s = float(max_frame_age_s)
        self._sink_factory = sink_factory or (lambda sz, fps: PyVirtualCamSink(sz, fps))
        self._clock = clock
        self._pre_io_hook = _pre_io_hook

        self._black_frame = make_opaque_safe_frame(self.size, (0, 0, 0))
        self._io_lock = Lock()
        self._state_lock = Lock()

        self._active = False
        self._status = "stopped"
        self._showing_black = True
        self._reason = "stopped"
        self._sink: VirtualCameraSink | None = None
        self._device: str | None = None
        self._backend: str | None = None
        self._last_error: str | None = None
        self._driver_failed = False
        self._blackout_confirmed_on_close = True

        self._session_epoch = 0
        self._state_seq = 0
        self._opened_at = float("-inf")
        self._min_generation = 0
        self._high_water_generation = 0
        self._high_water_frame_id = 0
        self._high_water_published_at = float("-inf")

        self._active_frame_key: tuple[int, int, float] | None = None
        self._last_sent_generation: int | None = None
        self._last_sent_frame_id: int | None = None
        self._last_protected_sent_at: float | None = None
        self._last_protected_captured_at: float | None = None
        self._last_protected_published_at: float | None = None

        self._protected_frames_sent = 0
        self._black_frames_sent = 0
        self._rejected_frames = 0
        self._ttl_expirations = 0

    def _snapshot_locked(self) -> VirtualCameraView:
        return VirtualCameraView(
            enabled=self._active,
            status=self._status,
            showing_black=self._showing_black,
            reason=self._reason,
            device=self._device,
            backend=self._backend,
            last_error=self._last_error,
            min_generation=self._min_generation,
            last_sent_generation=self._last_sent_generation,
            last_sent_frame_id=self._last_sent_frame_id,
            protected_frames_sent=self._protected_frames_sent,
            black_frames_sent=self._black_frames_sent,
            rejected_frames=self._rejected_frames,
            ttl_expirations=self._ttl_expirations,
            blackout_confirmed_on_close=self._blackout_confirmed_on_close,
        )

    def snapshot(self) -> VirtualCameraView:
        with self._state_lock:
            return self._snapshot_locked()

    def is_active(self) -> bool:
        with self._state_lock:
            return self._active

    def _raise_min_generation_locked(self, min_generation: int | None) -> None:
        if min_generation is None:
            return
        if type(min_generation) is not int or min_generation < 0:
            raise ValueError("min_generation sıfır veya pozitif tam sayı olmalı.")
        if min_generation > self._min_generation:
            self._min_generation = min_generation
        if min_generation > self._high_water_generation:
            self._high_water_generation = min_generation
            self._high_water_frame_id = 0
            self._high_water_published_at = float("-inf")

    def _clear_active_protected_locked(self) -> None:
        self._active_frame_key = None
        self._last_protected_sent_at = None
        self._last_protected_captured_at = None
        self._last_protected_published_at = None

    def _is_protected_expired_locked(self, now: float) -> bool:
        if self._showing_black or self._active_frame_key is None:
            return False
        if (
            self._last_protected_sent_at is None
            or self._last_protected_captured_at is None
            or self._last_protected_published_at is None
        ):
            return True
        sent_age = now - self._last_protected_sent_at
        pub_age = now - self._last_protected_published_at
        cap_age = now - self._last_protected_captured_at
        return (
            sent_age < 0.0
            or sent_age > self._frame_ttl_s
            or pub_age < 0.0
            or pub_age > self._frame_ttl_s
            or cap_age < 0.0
            or cap_age > self._max_frame_age_s
        )

    def _validate_pixels(self, pixels: object) -> bool:
        width, height = self.size
        return (
            isinstance(pixels, np.ndarray)
            and pixels.dtype == np.uint8
            and pixels.ndim == 3
            and pixels.shape == (height, width, 3)
            and pixels.size > 0
            and (not pixels.flags.writeable)
            and bool(pixels.flags.c_contiguous)
        )

    def _handle_send_error_under_io(
        self,
        sink: VirtualCameraSink,
        exc: Exception,
        *,
        during_blackout: bool,
        had_non_black: bool,
    ) -> None:
        close_err: str | None = None
        try:
            sink.close()
        except Exception as c_exc:
            close_err = f"Kapatma da başarısız ({type(c_exc).__name__}: {c_exc})"

        detail = (
            f"Sanal kamera sürücüsü siyah kare gönderirken hata verdi ({type(exc).__name__}: {exc}). "
            "Sürücünün son tamponu siyaha çevirdiği garanti edilemedi; sanal kamera kapatıldı, normal önizleme sürer."
            if during_blackout
            else (
                f"Sanal kamera sürücüsü kare gönderirken hata verdi ({type(exc).__name__}: {exc}). "
                + (
                    "Sürücü hatası nedeniyle son kare siyaha çevrilemeden çıkış kapatıldı; "
                    if had_non_black
                    else "Çıkış kapatıldı; "
                )
                + "normal önizleme sürer."
            )
        )
        if close_err is not None:
            detail = f"{detail} · {close_err}"

        with self._state_lock:
            self._active = False
            self._driver_failed = True
            self._session_epoch += 1
            self._state_seq += 1
            self._sink = None
            self._device = None
            self._backend = None
            self._clear_active_protected_locked()
            self._showing_black = True
            self._status = "error"
            self._reason = "driver_blackout_error" if during_blackout else "driver_send_error"
            self._last_error = detail
            self._blackout_confirmed_on_close = False

    def start(
        self,
        *,
        min_generation: int | None = None,
        after_frame_id: int | None = None,
    ) -> VirtualCameraView:
        """Explicit user opt-in start. Opens sink lazily and immediately sends opaque black.

        If `after_frame_id` is given alongside `min_generation`, any frame in that generation
        with `frame_id <= after_frame_id` (already published before virtual camera was enabled)
        is skipped so initial open stays opaque black until a genuinely new frame arrives.
        """
        if min_generation is not None and (type(min_generation) is not int or min_generation < 0):
            raise ValueError("min_generation sıfır veya pozitif tam sayı olmalı.")
        if after_frame_id is not None and (type(after_frame_id) is not int or after_frame_id < 0):
            raise ValueError("after_frame_id sıfır veya pozitif tam sayı olmalı.")

        with self._io_lock:
            with self._state_lock:
                if self._active and self._sink is not None:
                    self._raise_min_generation_locked(min_generation)
                    if (
                        after_frame_id is not None
                        and min_generation is not None
                        and min_generation == self._high_water_generation
                        and after_frame_id > self._high_water_frame_id
                    ):
                        self._high_water_frame_id = after_frame_id
                    return self._snapshot_locked()

            try:
                sink = self._sink_factory(self.size, self.target_fps)
                sink.open()
            except VirtualCameraUnavailableError as exc:
                with self._state_lock:
                    self._active = False
                    self._driver_failed = True
                    self._sink = None
                    self._device = None
                    self._backend = None
                    self._showing_black = True
                    self._status = "error"
                    self._reason = "driver_unavailable"
                    self._last_error = str(exc)
                    self._blackout_confirmed_on_close = True
                    return self._snapshot_locked()
            except Exception as exc:
                with self._state_lock:
                    self._active = False
                    self._driver_failed = True
                    self._sink = None
                    self._device = None
                    self._backend = None
                    self._showing_black = True
                    self._status = "error"
                    self._reason = "driver_open_error"
                    self._last_error = (
                        f"Sanal kamera açılamadı ({type(exc).__name__}: {exc}). Normal önizleme sürer."
                    )
                    self._blackout_confirmed_on_close = True
                    return self._snapshot_locked()

            # Initial open MUST emit an opaque black frame before any protected frame can pass.
            try:
                sink.send(self._black_frame)
            except Exception as exc:
                close_note = ""
                try:
                    sink.close()
                except Exception as c_exc:
                    close_note = f" · Kapatma hatası ({type(c_exc).__name__}: {c_exc})"
                with self._state_lock:
                    self._active = False
                    self._driver_failed = True
                    self._sink = None
                    self._device = None
                    self._backend = None
                    self._showing_black = True
                    self._status = "error"
                    self._reason = "initial_black_error"
                    self._last_error = (
                        f"Sanal kamera ilk açılış siyah karesini gönderemedi ({type(exc).__name__}: {exc}). "
                        f"Normal önizleme sürer.{close_note}"
                    )
                    self._blackout_confirmed_on_close = False
                    return self._snapshot_locked()

            now = float(self._clock())
            with self._state_lock:
                self._session_epoch += 1
                self._state_seq += 1
                self._sink = sink
                self._device = getattr(sink, "device", None)
                self._backend = getattr(sink, "backend", None)
                self._active = True
                self._driver_failed = False
                self._blackout_confirmed_on_close = True
                self._status = "active"
                self._showing_black = True
                self._reason = "initial_black"
                self._last_error = None
                self._opened_at = now
                self._clear_active_protected_locked()
                self._raise_min_generation_locked(min_generation)
                if (
                    after_frame_id is not None
                    and min_generation is not None
                    and min_generation == self._high_water_generation
                    and after_frame_id > self._high_water_frame_id
                ):
                    self._high_water_frame_id = after_frame_id
                self._black_frames_sent += 1
                return self._snapshot_locked()

    def force_black(
        self,
        *,
        min_generation: int | None = None,
        reason: str = "forced_black",
    ) -> VirtualCameraView:
        """Synchronously force opaque black output and reject older generations/frames."""
        if min_generation is not None and (type(min_generation) is not int or min_generation < 0):
            raise ValueError("min_generation sıfır veya pozitif tam sayı olmalı.")

        with self._state_lock:
            self._state_seq += 1
            self._raise_min_generation_locked(min_generation)
            self._clear_active_protected_locked()
            if not self._active:
                return self._snapshot_locked()
            if self._showing_black:
                self._reason = reason
                return self._snapshot_locked()

        with self._io_lock:
            with self._state_lock:
                if not self._active or self._sink is None:
                    return self._snapshot_locked()
                if self._showing_black:
                    self._reason = reason
                    return self._snapshot_locked()
                sink = self._sink
                session_epoch = self._session_epoch

            try:
                sink.send(self._black_frame)
            except Exception as exc:
                self._handle_send_error_under_io(
                    sink,
                    exc,
                    during_blackout=True,
                    had_non_black=True,
                )
                return self.snapshot()

            with self._state_lock:
                if self._session_epoch == session_epoch and self._active:
                    self._showing_black = True
                    self._reason = reason
                    self._black_frames_sent += 1
                return self._snapshot_locked()

    def stop(self, *, reason: str = "stopped") -> VirtualCameraView:
        """Synchronously disable output, send final best-effort black if needed, and close sink."""
        with self._state_lock:
            was_active = self._active
            self._active = False
            self._session_epoch += 1
            self._state_seq += 1
            self._clear_active_protected_locked()
            if self._sink is None and not was_active:
                if self._status != "error":
                    self._status = "stopped"
                    self._reason = reason
                return self._snapshot_locked()

        with self._io_lock:
            with self._state_lock:
                sink = self._sink
                driver_failed = self._driver_failed
                need_final_black = (sink is not None) and (not driver_failed) and (not self._showing_black)

            blackout_confirmed = True
            close_errors: list[str] = []
            if sink is not None:
                if need_final_black:
                    try:
                        sink.send(self._black_frame)
                    except Exception as exc:
                        blackout_confirmed = False
                        close_errors.append(
                            f"Kapatma öncesi siyah kare sürücüye gönderilemedi ({type(exc).__name__}: {exc})"
                        )
                    else:
                        with self._state_lock:
                            self._showing_black = True
                            self._black_frames_sent += 1
                try:
                    sink.close()
                except Exception as exc:
                    close_errors.append(
                        f"Sanal kamera sürücüsü kapatılamadı ({type(exc).__name__}: {exc})"
                    )

            with self._state_lock:
                self._sink = None
                self._device = None
                self._backend = None
                self._showing_black = True
                if close_errors:
                    self._driver_failed = True
                    self._blackout_confirmed_on_close = blackout_confirmed
                    self._status = "error"
                    self._reason = "driver_close_error"
                    self._last_error = " · ".join(close_errors)
                elif not self._driver_failed:
                    self._blackout_confirmed_on_close = True
                    self._status = "stopped"
                    self._reason = reason
                    self._last_error = None
                return self._snapshot_locked()

    def close(self) -> VirtualCameraView:
        """Alias for `stop(reason='closed')`."""
        return self.stop(reason="closed")

    def tick(self) -> bool:
        """Enforce monotonic frame TTL when no new approved frame has arrived.

        Returns True if TTL expiry triggered a transition to opaque black.
        """
        with self._state_lock:
            if not self._active or self._showing_black:
                return False
            if not self._is_protected_expired_locked(float(self._clock())):
                return False

        if self._pre_io_hook is not None:
            self._pre_io_hook("tick")

        with self._io_lock:
            with self._state_lock:
                if not self._active or self._sink is None or self._showing_black:
                    return False
                now = float(self._clock())
                if not self._is_protected_expired_locked(now):
                    return False
                sink = self._sink
                session_epoch = self._session_epoch
                self._state_seq += 1
                self._clear_active_protected_locked()

            try:
                sink.send(self._black_frame)
            except Exception as exc:
                self._handle_send_error_under_io(
                    sink,
                    exc,
                    during_blackout=True,
                    had_non_black=True,
                )
                return False

            with self._state_lock:
                if self._session_epoch == session_epoch and self._active:
                    self._showing_black = True
                    self._reason = "frame_ttl_expired"
                    self._black_frames_sent += 1
                    self._ttl_expirations += 1
                    return True
                return False

    def submit(self, frame: CameraDisplayFrame | None) -> bool:
        """Submit a frame from the separate camera sharing channel (`view.presentation`).

        Strictly rejects non-`CameraDisplayFrame` objects with `TypeError`, rejects silhouettes,
        writable/non-contiguous/mismatched buffers, stale timestamps, older/replayed frames,
        and enforces monotonic TTL.

        Returns True when the virtual camera is displaying a fresh approved masked frame or
        intentionally holding a still-fresh approved frame within TTL; False when inactive,
        opaque-black, rejected, or errored.
        """
        if frame is not None and not isinstance(frame, CameraDisplayFrame):
            with self._state_lock:
                self._rejected_frames += 1
                active = self._active
            if active:
                self.force_black(reason="invalid_frame_type")
            raise TypeError("Sanal kamera çıkışı yalnızca CameraDisplayFrame çıktısını kabul eder.")

        with self._state_lock:
            if not self._active:
                return False
            captured_epoch = self._session_epoch

        if self._pre_io_hook is not None:
            self._pre_io_hook("submit")

        with self._io_lock:
            with self._state_lock:
                if not self._active or self._sink is None or self._session_epoch != captured_epoch:
                    self._rejected_frames += 1
                    return False

                sink = self._sink
                session_epoch = self._session_epoch
                now = float(self._clock())

                # Case 1: None frame -> fail closed to black.
                if frame is None:
                    self._clear_active_protected_locked()
                    self._state_seq += 1
                    if self._showing_black:
                        self._reason = "no_frame"
                        return False
                    action = "black"
                    action_reason = "no_frame"
                    is_ttl_expiry = False
                    payload = self._black_frame
                    frame_key = None
                    state_seq = self._state_seq

                # Case 2: Silhouette frame -> NEVER allowed on virtual camera output!
                elif frame.is_silhouette:
                    self._rejected_frames += 1
                    if type(frame.generation) is int and frame.generation >= 0:
                        self._raise_min_generation_locked(frame.generation)
                    self._clear_active_protected_locked()
                    self._state_seq += 1
                    if self._showing_black:
                        self._reason = "silhouette_rejected"
                        return False
                    action = "black"
                    action_reason = "silhouette_rejected"
                    is_ttl_expiry = False
                    payload = self._black_frame
                    frame_key = None
                    state_seq = self._state_seq

                # Case 3: Invalid generation type or superseded generation.
                elif type(frame.generation) is not int or frame.generation < 0:
                    self._rejected_frames += 1
                    self._clear_active_protected_locked()
                    self._state_seq += 1
                    if self._showing_black:
                        self._reason = "invalid_generation"
                        return False
                    action = "black"
                    action_reason = "invalid_generation"
                    is_ttl_expiry = False
                    payload = self._black_frame
                    frame_key = None
                    state_seq = self._state_seq

                elif frame.generation < self._min_generation or frame.generation < self._high_water_generation:
                    self._rejected_frames += 1
                    # Never emit a stale generation; also enforce TTL on any currently displayed frame.
                    if self._is_protected_expired_locked(now):
                        self._clear_active_protected_locked()
                        self._state_seq += 1
                        action = "black"
                        action_reason = "frame_ttl_expired"
                        is_ttl_expiry = True
                        payload = self._black_frame
                        frame_key = None
                        state_seq = self._state_seq
                    else:
                        return False

                # Case 4: Opaque frame (e.g., target_uninitialized, track_lost, bystander_overlap, stale_frame).
                elif frame.opaque:
                    self._raise_min_generation_locked(frame.generation)
                    if type(frame.frame_id) is int and frame.frame_id > self._high_water_frame_id:
                        self._high_water_frame_id = frame.frame_id
                    if _is_valid_finite_time(frame.published_at):
                        self._high_water_published_at = max(
                            self._high_water_published_at, float(frame.published_at)
                        )
                    self._clear_active_protected_locked()
                    self._state_seq += 1
                    if self._showing_black:
                        self._reason = frame.reason or "opaque_safe"
                        return False
                    action = "black"
                    action_reason = frame.reason or "opaque_safe"
                    is_ttl_expiry = False
                    payload = self._black_frame
                    frame_key = None
                    state_seq = self._state_seq

                # Case 5: Non-opaque (PROTECTED) candidate frame -> strict validation!
                else:
                    valid_header = (
                        frame.state == CameraFrameState.PROTECTED
                        and type(frame.frame_id) is int
                        and frame.frame_id > 0
                        and _is_valid_finite_time(frame.captured_at)
                        and _is_valid_finite_time(frame.published_at)
                        and float(frame.published_at) >= float(frame.captured_at)
                        and self._validate_pixels(frame.image)
                    )
                    if not valid_header:
                        self._rejected_frames += 1
                        self._raise_min_generation_locked(frame.generation)
                        self._clear_active_protected_locked()
                        self._state_seq += 1
                        if self._showing_black:
                            self._reason = "invalid_protected_frame"
                            return False
                        action = "black"
                        action_reason = "invalid_protected_frame"
                        is_ttl_expiry = False
                        payload = self._black_frame
                        frame_key = None
                        state_seq = self._state_seq
                    else:
                        fid = int(frame.frame_id)
                        pub_at = float(frame.published_at)
                        cap_at = float(frame.captured_at)
                        frame_key = (frame.generation, fid, pub_at)

                        # 5a: Currently active displayed protected frame -> enforce monotonic TTL, no re-send!
                        if not self._showing_black and self._active_frame_key == frame_key:
                            if self._is_protected_expired_locked(now):
                                self._clear_active_protected_locked()
                                self._state_seq += 1
                                action = "black"
                                action_reason = "frame_ttl_expired"
                                is_ttl_expiry = True
                                payload = self._black_frame
                                state_seq = self._state_seq
                            else:
                                return True

                        # 5b: Anti-replay: reject pre-open, replayed, or non-monotonic frames.
                        elif (
                            pub_at < self._opened_at
                            or (
                                frame.generation == self._high_water_generation
                                and (fid <= self._high_water_frame_id or pub_at < self._high_water_published_at)
                            )
                        ):
                            self._rejected_frames += 1
                            if self._is_protected_expired_locked(now):
                                self._clear_active_protected_locked()
                                self._state_seq += 1
                                action = "black"
                                action_reason = "frame_ttl_expired"
                                is_ttl_expiry = True
                                payload = self._black_frame
                                state_seq = self._state_seq
                            else:
                                return False

                        # 5c: Freshness check against monotonic clock.
                        elif (
                            (now - cap_at) < 0.0
                            or (now - cap_at) > self._max_frame_age_s
                            or (now - pub_at) < 0.0
                            or (now - pub_at) > self._frame_ttl_s
                        ):
                            self._rejected_frames += 1
                            self._raise_min_generation_locked(frame.generation)
                            if fid > self._high_water_frame_id:
                                self._high_water_frame_id = fid
                            self._high_water_published_at = max(self._high_water_published_at, pub_at)
                            self._clear_active_protected_locked()
                            self._state_seq += 1
                            if self._showing_black:
                                self._reason = "stale_frame"
                                return False
                            action = "black"
                            action_reason = "stale_frame"
                            is_ttl_expiry = False
                            payload = self._black_frame
                            state_seq = self._state_seq

                        # 5d: Approved, fresh, sealed, contiguous, monotonic masked frame!
                        else:
                            # Advance watermarks and mark sink non-black BEFORE releasing _state_lock
                            # so any concurrent stop()/force_black() knows it must overwrite with black
                            # and this frame can never be replayed even if sink.send() errors.
                            self._raise_min_generation_locked(frame.generation)
                            self._high_water_generation = frame.generation
                            self._high_water_frame_id = fid
                            self._high_water_published_at = pub_at
                            self._showing_black = False
                            state_seq = self._state_seq
                            action = "protected"
                            action_reason = "ok"
                            is_ttl_expiry = False
                            payload = frame.image

            # Perform driver I/O while holding ONLY _io_lock (never _state_lock).
            try:
                sink.send(payload)
            except Exception as exc:
                self._handle_send_error_under_io(
                    sink,
                    exc,
                    during_blackout=(action == "black"),
                    had_non_black=True,
                )
                return False

            with self._state_lock:
                if action == "black":
                    if self._session_epoch == session_epoch and self._active:
                        self._showing_black = True
                        self._reason = action_reason
                        self._black_frames_sent += 1
                        if is_ttl_expiry:
                            self._ttl_expirations += 1
                    return False

                # Protected send completed.
                self._protected_frames_sent += 1
                if (
                    self._session_epoch == session_epoch
                    and self._state_seq == state_seq
                    and self._active
                    and frame is not None
                    and frame_key is not None
                ):
                    self._active_frame_key = frame_key
                    self._last_sent_generation = frame.generation
                    self._last_sent_frame_id = int(frame.frame_id)
                    self._last_protected_sent_at = now
                    self._last_protected_captured_at = float(frame.captured_at)
                    self._last_protected_published_at = float(frame.published_at)
                    self._reason = "ok"
                    return True
                # A concurrent stop()/force_black() invalidated this send while in flight;
                # leave _showing_black=False so the waiting blackout/close overwrites the driver.
                return False
