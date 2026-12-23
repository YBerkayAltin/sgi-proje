"""Headless Phase 3 camera privacy core with fail-closed opaque fallback and priority masking."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import StrEnum
from math import isfinite
from operator import index
from time import perf_counter
from typing import Protocol, runtime_checkable

import numpy as np

from masking import (
    CleanPlateBackground,
    MaskStyle,
    apply_pixel_mask,
    boxes_to_mask,
    compose_privacy_mask,
    dilate_mask,
    require_box,
    require_image,
    require_mask,
)
from ocr import Image
from sam2_tracker import PersonTracker, TrackResult, TrackStatus, TrackerPrompt, validate_track_result
from visual_yolo import YOLO_CLASSES, YoloDetector, YoloHit, YoloResult, yolo_score_threshold


CAMERA_PRIORITY_CLASSES: frozenset[str] = frozenset({
    "cell_phone",
    "credit_card",
    "id_card",
    "qr_code",
    "laptop",
    "screen",
})
CAMERA_PERSON_CLASSES: frozenset[str] = frozenset({"person", "face"})


class CameraFrameState(StrEnum):
    PROTECTED = "protected"
    OPAQUE_SAFE = "opaque_safe"


@runtime_checkable
class CameraYoloDetector(Protocol):
    def scan(
        self,
        frame_id: int,
        image: Image,
        *,
        include_masks: bool = True,
        qr_fallback: bool = True,
    ) -> YoloResult:
        ...


@runtime_checkable
class YoloGuidedPersonTracker(PersonTracker, Protocol):
    """Optional tracker protocol that consumes the already-validated current-frame YoloResult."""

    def select_target_with_yolo(
        self,
        frame_id: int,
        image: Image,
        prompt: TrackerPrompt,
        yolo_result: YoloResult,
    ) -> TrackResult:
        ...

    def track_with_yolo(
        self,
        frame_id: int,
        image: Image,
        yolo_result: YoloResult,
    ) -> TrackResult:
        ...


@dataclass(frozen=True)
class CameraPrivacyConfig:
    style: MaskStyle = "blur"
    priority_style: MaskStyle | None = None
    bystander_style: MaskStyle | None = None
    object_style: MaskStyle | None = None
    mask_background: bool = False
    priority_classes: frozenset[str] = CAMERA_PRIORITY_CLASSES
    protect_selected_face: bool = False
    fail_closed_on_bystander_overlap: bool = True
    localize_identity_hold: bool = False
    require_yolo_person_confirmation: bool = True
    max_unconfirmed_frames: int | None = 5
    include_yolo_masks: bool = True
    qr_fallback: bool = True
    min_track_score: float = 0.50
    min_target_area_px: int = 64
    max_target_area_ratio: float = 0.95
    target_match_iou: float = 0.35
    target_match_cover: float = 0.50
    selected_face_containment: float = 0.75
    mask_dilation: int = 4
    priority_dilation: int = 4
    background_dilation: int = 0
    bystander_hold_frames: int = 0
    bystander_hold_dilation: int = 0
    bystander_entry_dilation: int = 0
    bystander_velocity_dilation_max: int = 0
    priority_hold_frames: int = 0
    feather: int = 0
    blur_ksize: int = 31
    pixel_size: int = 16
    opaque_color: tuple[int, int, int] = (0, 0, 0)
    clean_plate_alpha: float = 0.05
    clean_plate_inpaint_scale: float = 0.25
    clean_plate_inpaint_radius: float = 3.0
    clean_plate_exclude_dilation: int = 2

    def __post_init__(self) -> None:
        valid_styles = ("solid", "blur", "pixelate", "invisible")
        if self.style not in valid_styles:
            raise ValueError("Kamera maske stili geçersiz.")
        for label, value in (
            ("priority_style", self.priority_style),
            ("bystander_style", self.bystander_style),
            ("object_style", self.object_style),
        ):
            if value is not None and value not in valid_styles:
                raise ValueError(f"Kamera maske stili geçersiz ({label}).")
        if self.mask_background and any(
            value == "invisible"
            for value in (self.style, self.priority_style, self.bystander_style, self.object_style)
        ):
            raise ValueError("Arka plan gizliyken 'invisible' stili kullanılamaz.")
        if self.require_yolo_person_confirmation is not True:
            raise ValueError(
                "Güvenli yayında YOLO kişi doğrulaması kapatılamaz; SAM tek başına hedefi doğrulayamaz."
            )
        if self.max_unconfirmed_frames is not None and (
            type(self.max_unconfirmed_frames) is not int or self.max_unconfirmed_frames < 1
        ):
            raise ValueError("Maksimum doğrulanmamış ardışık kare sayısı pozitif tam sayı veya None olmalı.")
        if not isinstance(self.priority_classes, frozenset) or not self.priority_classes.issubset(YOLO_CLASSES):
            raise ValueError("Öncelikli YOLO sınıfları geçersiz.")
        if not (0.0 <= self.min_track_score <= 1.0):
            raise ValueError("Minimum takip skoru 0 ile 1 arasında olmalı.")
        if type(self.min_target_area_px) is not int or self.min_target_area_px < 1:
            raise ValueError("Minimum hedef alan pozitif tam sayı olmalı.")
        if not (0.0 < self.max_target_area_ratio <= 1.0):
            raise ValueError("Maksimum hedef alan oranı (0, 1] aralığında olmalı.")
        if not (0.0 < self.target_match_iou <= 1.0) or not (0.0 < self.target_match_cover <= 1.0):
            raise ValueError("Hedef kişi eşleşme eşikleri (0, 1] aralığında olmalı.")
        if not (0.0 < self.selected_face_containment <= 1.0):
            raise ValueError("Seçili yüz kapsama eşiği (0, 1] aralığında olmalı.")
        for name, value in (
            ("mask_dilation", self.mask_dilation),
            ("priority_dilation", self.priority_dilation),
            ("background_dilation", self.background_dilation),
            ("bystander_hold_frames", self.bystander_hold_frames),
            ("bystander_hold_dilation", self.bystander_hold_dilation),
            ("bystander_entry_dilation", self.bystander_entry_dilation),
            ("bystander_velocity_dilation_max", self.bystander_velocity_dilation_max),
            ("priority_hold_frames", self.priority_hold_frames),
            ("feather", self.feather),
            ("clean_plate_exclude_dilation", self.clean_plate_exclude_dilation),
        ):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} sıfır veya pozitif tam sayı olmalı.")
        if not isfinite(self.clean_plate_alpha) or not (0.0 < self.clean_plate_alpha <= 1.0):
            raise ValueError("clean_plate_alpha (0, 1] aralığında olmalı.")
        if not isfinite(self.clean_plate_inpaint_scale) or not (0.0 < self.clean_plate_inpaint_scale <= 1.0):
            raise ValueError("clean_plate_inpaint_scale (0, 1] aralığında olmalı.")
        if not isfinite(self.clean_plate_inpaint_radius) or self.clean_plate_inpaint_radius <= 0.0:
            raise ValueError("clean_plate_inpaint_radius pozitif olmalı.")
        if type(self.blur_ksize) is not int or self.blur_ksize < 3 or self.blur_ksize % 2 == 0:
            raise ValueError("Bulanıklaştırma çekirdeği en az 3 ve tek tam sayı olmalı.")
        if type(self.pixel_size) is not int or self.pixel_size < 2:
            raise ValueError("Pikselleştirme boyutu en az 2 olmalı.")
        if (len(self.opaque_color) != 3
                or any(isinstance(c, (bool, np.bool_)) or not (0 <= index(c) <= 255) for c in self.opaque_color)):
            raise ValueError("Opak güvenli renk 3 adet 0..255 BGR değeri olmalı.")


@dataclass(frozen=True)
class CameraMetrics:
    yolo_ms: float = 0.0
    tracker_ms: float = 0.0
    mask_ms: float = 0.0
    total_ms: float = 0.0
    masked_ratio: float = 1.0
    priority_hit_count: int = 0
    bystander_count: int = 0
    target_area_px: int = 0
    tracker_score: float = 0.0
    tracker_backend: str = "unknown"
    tracker_real_model: bool = False
    yolo_real_model: bool = False
    clean_plate_coverage: float = 0.0
    face_enrolled: bool = False
    face_similarity: float | None = None


@dataclass(frozen=True)
class CameraSafeOutput:
    """Only masked or opaque-safe output ever leaves the camera privacy core."""

    image: Image = field(repr=False, compare=False)
    state: CameraFrameState
    frame_id: int | None
    opaque: bool
    reason: str
    metrics: CameraMetrics
    protected_labels: tuple[str, ...] = ()


def make_opaque_safe_frame(
    size: tuple[int, int],
    color: tuple[int, int, int] = (0, 0, 0),
) -> Image:
    """Create a fresh, independent, read-only opaque BGR frame."""
    width, height = size
    if min(width, height) <= 0:
        raise ValueError("Kare boyutu pozitif olmalı.")
    frame = np.empty((height, width, 3), dtype=np.uint8)
    frame[:, :] = color
    frame.setflags(write=False)
    return frame


def validate_yolo_result(
    result: YoloResult,
    *,
    expected_frame_id: int,
    expected_size: tuple[int, int],
) -> tuple[bool, str | None]:
    """Fail-closed validation of YOLO detection/segmentation results."""
    if not isinstance(result, YoloResult):
        return False, "yolo_invalid"
    if type(result.frame_id) is not int or result.frame_id != expected_frame_id:
        return False, "yolo_frame_mismatch"
    if result.size != expected_size:
        return False, "yolo_size_mismatch"
    if result.error is not None:
        return False, "yolo_error"
    for hit in result.hits:
        if not isinstance(hit, YoloHit):
            return False, "yolo_invalid"
        if hit.label not in YOLO_CLASSES:
            return False, "yolo_invalid"
        if not isfinite(hit.score) or hit.score < yolo_score_threshold(hit.label) or hit.score > 1.0:
            return False, "yolo_invalid"
        try:
            clipped = require_box(hit.bounds, expected_size)
        except (ValueError, TypeError):
            return False, "yolo_invalid"
        if clipped != hit.bounds:
            return False, "yolo_invalid"
        if hit.mask is not None:
            try:
                require_mask(hit.mask, expected_size)
            except ValueError:
                return False, "yolo_invalid"
    return True, None


def _hit_mask(hit: YoloHit, size: tuple[int, int]) -> np.ndarray:
    if hit.mask is not None and np.any(hit.mask):
        return hit.mask
    return boxes_to_mask((hit.bounds,), size)


@dataclass(frozen=True)
class _HeldMaskEntry:
    seen_frame_id: int
    mask: np.ndarray = field(repr=False, compare=False)
    overlapped_target: bool = False


class CameraPrivacySession:
    """Fail-closed headless camera privacy processor.

    Enforces:
    - Verified selected-person tracking via `PersonTracker` strictly cross-checked against YOLO.
      SAM alone never authorizes broadcast: the effective allow_mask is bounded to the intersection
      of the tracker mask and the single YOLO-confirmed target person mask.
    - YOLO protection for bystanders and sensitive objects (person/face/phone/card/id/qr/laptop/screen)
      with strict priority over the selected person's allow_mask.
    - Opaque safe output on uninitialized target, tracking loss, ambiguity, bystander overlap,
      missing/failed/ambiguous detector confirmation, invalid/stale frame, or corrupted model outputs.
    - Immutable, independent output buffers; raw camera frames never leave this boundary.
    - Limitation: detector false negatives (missed objects/people) cannot be guaranteed zero-leakage.
    """

    def __init__(
        self,
        size: tuple[int, int],
        detector: CameraYoloDetector,
        tracker: PersonTracker,
        config: CameraPrivacyConfig = CameraPrivacyConfig(),
    ) -> None:
        if len(size) != 2 or any(isinstance(v, (bool, np.bool_)) for v in size):
            raise ValueError("Oturum kare boyutu (genişlik, yükseklik) tam sayı çifti olmalı.")
        width, height = index(size[0]), index(size[1])
        if min(width, height) <= 0:
            raise ValueError("Oturum kare boyutu pozitif olmalı.")
        self.size = (width, height)
        self._detector = detector
        self._tracker = tracker
        self.config = config
        self._target_selected = False
        self._last_frame_id: int | None = None
        self._unconfirmed_streak: int = 0
        self._held_bystanders: list[_HeldMaskEntry] = []
        self._held_priority: list[_HeldMaskEntry] = []
        self._held_selected_faces: list[_HeldMaskEntry] = []
        self._last_bystander_frame_id: int | None = None
        self._last_bystander_masks: tuple[np.ndarray, ...] = ()
        self._clean_plate: CleanPlateBackground | None = None
        self._last_confirmed_person: np.ndarray | None = None
        self._last_confirmed_frame_id: int | None = None
        self._last_overlap_frame: int | None = None
        self._last_overlap_zone: np.ndarray | None = None
        self._room_reference: Image | None = None

    @property
    def target_selected(self) -> bool:
        return self._target_selected

    @property
    def last_frame_id(self) -> int | None:
        return self._last_frame_id

    @property
    def unconfirmed_streak(self) -> int:
        return self._unconfirmed_streak

    def _detector_is_real(self) -> bool:
        return bool(getattr(self._detector, "is_real_model", isinstance(self._detector, YoloDetector)))

    def _tracker_is_real(self) -> bool:
        return bool(getattr(self._tracker, "is_real_model", False))

    def _tracker_backend(self) -> str:
        return str(getattr(self._tracker, "backend_name", type(self._tracker).__name__))

    def _clear_transient_masks(self) -> None:
        self._last_confirmed_person = None
        self._last_confirmed_frame_id = None
        self._last_overlap_frame = None
        self._last_overlap_zone = None
        self._room_reference = None
        self._held_bystanders.clear()
        self._held_priority.clear()
        self._held_selected_faces.clear()
        self._last_bystander_frame_id = None
        self._last_bystander_masks = ()
        self._clean_plate = None

    def reset_clean_plate(self) -> None:
        if self._clean_plate is not None:
            self._clean_plate.reset()

    def _uses_invisibility(self, cfg: CameraPrivacyConfig | None = None) -> bool:
        c = cfg or self.config
        eff_bystander = c.bystander_style or c.priority_style or c.style
        eff_object = c.object_style or c.priority_style or c.style
        return "invisible" in (c.style, eff_bystander, eff_object)

    def set_config(self, config: CameraPrivacyConfig) -> None:
        old = self.config
        self.config = config
        if (
            not self._uses_invisibility(config)
            or old.clean_plate_alpha != config.clean_plate_alpha
            or old.clean_plate_inpaint_scale != config.clean_plate_inpaint_scale
            or old.clean_plate_inpaint_radius != config.clean_plate_inpaint_radius
        ):
            self._clean_plate = None

    def _record_overlap_bystanders(
        self,
        frame_id: int,
        overlap_masks: list[np.ndarray],
        disjoint_masks: list[np.ndarray] = (),  # type: ignore[assignment]
    ) -> None:
        if self.config.bystander_hold_frames <= 0:
            self._held_bystanders.clear()
            return
        all_new = list(overlap_masks) + list(disjoint_masks)
        next_entries: list[_HeldMaskEntry] = []
        for entry in self._held_bystanders:
            age = frame_id - entry.seen_frame_id
            if 0 < age <= self.config.bystander_hold_frames and not any(
                np.any(entry.mask & cur) for cur in all_new
            ):
                next_entries.append(entry)
        for m in overlap_masks:
            next_entries.append(_HeldMaskEntry(frame_id, m.copy(), overlapped_target=True))
        for m in disjoint_masks:
            next_entries.append(_HeldMaskEntry(frame_id, m.copy(), overlapped_target=False))
        self._held_bystanders = next_entries
        self._last_bystander_frame_id = frame_id
        self._last_bystander_masks = tuple(m.copy() for m in all_new)

    def reset_target(self) -> None:
        self._target_selected = False
        self._unconfirmed_streak = 0
        self._clear_transient_masks()
        try:
            self._tracker.reset()
        except Exception:
            pass

    def _record_unconfirmed_failure(self) -> None:
        if not self._target_selected:
            return
        self._unconfirmed_streak += 1
        limit = self.config.max_unconfirmed_frames
        if limit is not None and self._unconfirmed_streak >= limit:
            self.reset_target()

    def _opaque(
        self,
        frame_id: int | None,
        reason: str,
        *,
        started: float,
        yolo_ms: float = 0.0,
        tracker_ms: float = 0.0,
        priority_hit_count: int = 0,
        bystander_count: int = 0,
        target_area_px: int = 0,
        tracker_score: float = 0.0,
        protected_labels: tuple[str, ...] = (),
    ) -> CameraSafeOutput:
        mask_started = perf_counter()
        image = make_opaque_safe_frame(self.size, self.config.opaque_color)
        mask_ms = (perf_counter() - mask_started) * 1000.0
        total_ms = (perf_counter() - started) * 1000.0
        metrics = CameraMetrics(
            yolo_ms=yolo_ms,
            tracker_ms=tracker_ms,
            mask_ms=mask_ms,
            total_ms=total_ms,
            masked_ratio=1.0,
            priority_hit_count=priority_hit_count,
            bystander_count=bystander_count,
            target_area_px=target_area_px,
            tracker_score=tracker_score,
            tracker_backend=self._tracker_backend(),
            tracker_real_model=self._tracker_is_real(),
            yolo_real_model=self._detector_is_real(),
        )
        return CameraSafeOutput(
            image=image,
            state=CameraFrameState.OPAQUE_SAFE,
            frame_id=frame_id,
            opaque=True,
            reason=reason,
            metrics=metrics,
            protected_labels=protected_labels,
        )

    def _identity_hold(self, frame_id, image, detections, **timing) -> CameraSafeOutput:
        """Keep the room visible while all plausible people are locally covered."""
        fallback = self._opaque(frame_id, "identity_hold", **timing)
        if self.config.mask_background or not self.config.localize_identity_hold or not self._target_selected:
            return fallback
        persons = [hit for hit in detections.hits if hit.label == "person"]
        recent_overlap = (self._last_overlap_frame is not None and
                          frame_id - self._last_overlap_frame <= 6)
        hold_with_boxes = recent_overlap or len(persons) != 1
        mask = np.zeros(image.shape[:2], dtype=bool)
        for hit in detections.hits:
            if hit.label in self.config.priority_classes or hit.label == "face":
                mask |= boxes_to_mask((hit.bounds,), self.size)
            elif hit.label == "person":
                mask |= boxes_to_mask((hit.bounds,), self.size) if hold_with_boxes else _hit_mask(hit, self.size)
        recent_target = (self._last_confirmed_frame_id is not None and
                         0 < (frame_id - self._last_confirmed_frame_id) <= 2)
        if self._last_confirmed_person is not None and (recent_overlap or (not persons and recent_target)):
            mask |= self._last_confirmed_person
        for entry in self._held_bystanders:
            if 0 < (frame_id - entry.seen_frame_id) <= self.config.bystander_hold_frames:
                mask |= entry.mask
        for entry in self._held_priority:
            if 0 < (frame_id - entry.seen_frame_id) <= self.config.priority_hold_frames:
                mask |= entry.mask
        if self._last_overlap_frame is not None and self._last_overlap_zone is not None:
            age = frame_id - self._last_overlap_frame
            if 0 <= age <= 6:
                extension = dilate_mask(self._last_overlap_zone, 18 * age)
                if self._room_reference is not None:
                    changed = np.any(image != self._room_reference, axis=2)
                    extension &= dilate_mask(changed, 8) | self._last_overlap_zone
                mask |= extension
        if not mask.any():
            # Empty room verified by YOLO (zero persons, faces, priority items, and expired holds).
            if self._clean_plate is not None and self._uses_invisibility():
                self._clean_plate.update(image, mask)
            output = image.copy(order="C")
            output.setflags(write=False)
            return replace(fallback, image=output, state=CameraFrameState.PROTECTED, opaque=False,
                           metrics=replace(fallback.metrics, masked_ratio=0.0,
                                           total_ms=(perf_counter() - timing["started"]) * 1000))
        mask = dilate_mask(mask, max(self.config.mask_dilation, self.config.priority_dilation) + 4)
        eff_style = self.config.bystander_style or self.config.priority_style or self.config.style
        output = image.copy(order="C")
        if eff_style == "invisible":
            if self._clean_plate is None:
                self._clean_plate = CleanPlateBackground(
                    self.size,
                    ema_alpha=self.config.clean_plate_alpha,
                    inpaint_scale=self.config.clean_plate_inpaint_scale,
                    inpaint_radius=self.config.clean_plate_inpaint_radius,
                )
            self._clean_plate.update(image, mask)
            bg_plate = self._clean_plate.render_background(image, mask, occupied_mask=mask)
            output = apply_pixel_mask(
                output,
                mask,
                style="invisible",
                background=bg_plate,
                feather=self.config.feather,
            )
        elif eff_style in ("pixelate", "blur"):
            output = apply_pixel_mask(
                output,
                mask,
                style=eff_style,
                blur_ksize=self.config.blur_ksize,
                pixel_size=self.config.pixel_size,
                feather=self.config.feather,
            )
        else:
            output[mask] = self.config.opaque_color
        output.setflags(write=False)
        return replace(fallback, image=output, state=CameraFrameState.PROTECTED, opaque=False,
                       metrics=replace(fallback.metrics, masked_ratio=float(mask.mean()),
                                       total_ms=(perf_counter() - timing["started"]) * 1000))

    def _validate_frame_header(self, frame_id: int, image: Image, started: float) -> CameraSafeOutput | None:
        if type(frame_id) is not int or frame_id <= 0:
            return self._opaque(None, "invalid_frame_id", started=started)
        if self._last_frame_id is not None and frame_id <= self._last_frame_id:
            return self._opaque(frame_id, "stale_frame", started=started)
        try:
            require_image(image, self.size)
        except ValueError:
            return self._opaque(frame_id, "invalid_frame", started=started)
        self._last_frame_id = frame_id
        return None

    def _run_pipeline(
        self,
        frame_id: int,
        image: Image,
        *,
        prompt: TrackerPrompt | None,
        started: float,
    ) -> CameraSafeOutput:
        # Step 1: Run and strictly validate YOLO detection/segmentation.
        yolo_started = perf_counter()
        try:
            yolo_result = self._detector.scan(
                frame_id,
                image,
                include_masks=self.config.include_yolo_masks,
                qr_fallback=self.config.qr_fallback,
            )
        except Exception:
            yolo_ms = (perf_counter() - yolo_started) * 1000.0
            return self._opaque(frame_id, "yolo_error", started=started, yolo_ms=yolo_ms)
        yolo_ms = (perf_counter() - yolo_started) * 1000.0

        yolo_ok, yolo_reason = validate_yolo_result(
            yolo_result,
            expected_frame_id=frame_id,
            expected_size=self.size,
        )
        if not yolo_ok:
            return self._opaque(frame_id, yolo_reason or "yolo_invalid", started=started, yolo_ms=yolo_ms)

        # Step 2: Run and strictly validate selected-person tracker.
        tracker_started = perf_counter()
        try:
            if prompt is not None:
                prompt.validate_for_size(self.size)
                if hasattr(self._tracker, "select_target_with_yolo"):
                    track_result: TrackResult = self._tracker.select_target_with_yolo(
                        frame_id, image, prompt, yolo_result
                    )
                else:
                    track_result = self._tracker.select_target(frame_id, image, prompt)
            else:
                if hasattr(self._tracker, "track_with_yolo"):
                    track_result = self._tracker.track_with_yolo(frame_id, image, yolo_result)
                else:
                    track_result = self._tracker.track(frame_id, image)
        except ValueError:
            tracker_ms = (perf_counter() - tracker_started) * 1000.0
            reason = "invalid_prompt" if prompt is not None else "tracker_error"
            return self._opaque(frame_id, reason, started=started, yolo_ms=yolo_ms, tracker_ms=tracker_ms)
        except Exception:
            tracker_ms = (perf_counter() - tracker_started) * 1000.0
            return self._opaque(frame_id, "tracker_error", started=started, yolo_ms=yolo_ms, tracker_ms=tracker_ms)
        tracker_ms = (perf_counter() - tracker_started) * 1000.0

        if self.config.localize_identity_hold and not self.config.mask_background and prompt is None:
            track_confirmed = isinstance(track_result, TrackResult) and track_result.status == TrackStatus.TRACKED
            if track_confirmed:
                # Tracker already verified identity (biometric face check is enforced during overlap).
                # Bystander masks still override allow_mask with strict priority in Step 4.
                self._last_overlap_frame = None
                self._last_overlap_zone = None
            else:
                people = tuple(hit.bounds for hit in yolo_result.hits if hit.label in ("person", "face"))
                overlap = getattr(self._tracker, "last_overlap", False)
                if overlap and people:
                    self._last_overlap_frame = frame_id
                    self._last_overlap_zone = boxes_to_mask(people, self.size)
                recent_overlap = self._last_overlap_frame is not None and frame_id - self._last_overlap_frame <= 6
                if overlap or recent_overlap:
                    return self._identity_hold(frame_id, image, yolo_result, started=started,
                                               yolo_ms=yolo_ms, tracker_ms=tracker_ms)

        track_ok, track_reason, allow_mask = validate_track_result(
            track_result,
            expected_frame_id=frame_id,
            expected_size=self.size,
            min_score=self.config.min_track_score,
            min_area_px=self.config.min_target_area_px,
            max_area_ratio=self.config.max_target_area_ratio,
        )
        if not track_ok or allow_mask is None:
            if (self.config.localize_identity_hold and not self.config.mask_background and prompt is None
                    and isinstance(track_result, TrackResult)
                    and track_result.status in (TrackStatus.AMBIGUOUS, TrackStatus.LOST)):
                return self._identity_hold(frame_id, image, yolo_result, started=started,
                                           yolo_ms=yolo_ms, tracker_ms=tracker_ms)
            return self._opaque(
                frame_id,
                track_reason or "tracker_invalid",
                started=started,
                yolo_ms=yolo_ms,
                tracker_ms=tracker_ms,
                tracker_score=float(track_result.score) if isinstance(track_result, TrackResult) and isfinite(track_result.score) else 0.0,
            )

        target_area_px = int(np.count_nonzero(allow_mask))
        tracker_score = float(track_result.score)

        # Step 3: Cross-check YOLO persons, faces, and priority sensitive items against allow_mask.
        mask_started = perf_counter()
        person_hits: list[tuple[YoloHit, np.ndarray]] = []
        face_hits: list[tuple[YoloHit, np.ndarray]] = []
        priority_hits: list[tuple[YoloHit, np.ndarray]] = []
        for hit in yolo_result.hits:
            mask = _hit_mask(hit, self.size)
            if hit.label in self.config.priority_classes:
                priority_hits.append((hit, mask))
            elif hit.label == "person":
                person_hits.append((hit, mask))
            elif hit.label == "face":
                face_hits.append((hit, mask))

        matched_person_indices: list[int] = []
        for idx, (_, p_mask) in enumerate(person_hits):
            p_area = int(np.count_nonzero(p_mask))
            inter = int(np.count_nonzero(p_mask & allow_mask))
            if inter == 0 or p_area == 0:
                continue
            union = target_area_px + p_area - inter
            iou = inter / union if union > 0 else 0.0
            allow_cover = inter / target_area_px
            hit_cover = inter / p_area
            if (iou >= self.config.target_match_iou
                    or (allow_cover >= self.config.target_match_cover and hit_cover >= self.config.target_match_cover)):
                matched_person_indices.append(idx)

        if len(matched_person_indices) > 1:
            competing = [person_hits[i][1] for i in matched_person_indices]
            others = [p_mask for idx, (_, p_mask) in enumerate(person_hits) if idx not in matched_person_indices]
            self._record_overlap_bystanders(frame_id, competing, others)
            if self.config.localize_identity_hold and not self.config.mask_background and prompt is None:
                return self._identity_hold(frame_id, image, yolo_result, started=started,
                                           yolo_ms=yolo_ms, tracker_ms=tracker_ms)
            return self._opaque(
                frame_id,
                "bystander_overlap",
                started=started,
                yolo_ms=yolo_ms,
                tracker_ms=tracker_ms,
                priority_hit_count=len(priority_hits),
                bystander_count=len(person_hits) - 1,
                target_area_px=target_area_px,
                tracker_score=tracker_score,
            )

        if len(matched_person_indices) == 0:
            return self._opaque(
                frame_id,
                "yolo_person_unconfirmed",
                started=started,
                yolo_ms=yolo_ms,
                tracker_ms=tracker_ms,
                priority_hit_count=len(priority_hits),
                bystander_count=len(person_hits),
                target_area_px=target_area_px,
                tracker_score=tracker_score,
            )

        matched_idx = matched_person_indices[0]
        matched_person_mask = person_hits[matched_idx][1]
        # SAM alone never verifies the target: bound allow_mask strictly to the YOLO-confirmed target.
        effective_allow_mask = allow_mask & matched_person_mask
        effective_target_area_px = int(np.count_nonzero(effective_allow_mask))
        if effective_target_area_px < self.config.min_target_area_px:
            return self._opaque(
                frame_id,
                "yolo_person_unconfirmed",
                started=started,
                yolo_ms=yolo_ms,
                tracker_ms=tracker_ms,
                priority_hit_count=len(priority_hits),
                bystander_count=len(person_hits),
                target_area_px=effective_target_area_px,
                tracker_score=tracker_score,
            )

        target_union_mask = allow_mask | matched_person_mask
        matched_set = {matched_idx}
        width, height = self.size
        mask_areas: list[np.ndarray] = []
        priority_areas: list[np.ndarray] = []
        protected_labels: list[str] = []

        if self.config.mask_background:
            mask_areas.append(np.ones((height, width), dtype=bool))

        # Union raw masks per dilation radius before dilating once (bit-exact: dilate(A|B) == dilate(A)|dilate(B)).
        person_priority_raw: np.ndarray | None = None
        bystander_entry_raw: np.ndarray | None = None
        bystander_velocity_raw: dict[int, np.ndarray] = {}
        object_priority_raw: np.ndarray | None = None
        selected_face_raw: np.ndarray | None = None

        prev_bystander_masks: list[np.ndarray] = [
            entry.mask
            for entry in self._held_bystanders
            if 0 < (frame_id - entry.seen_frame_id) <= max(1, self.config.bystander_hold_frames)
        ]
        if self._last_bystander_frame_id == frame_id - 1 and self._last_bystander_masks:
            prev_bystander_masks.extend(self._last_bystander_masks)
        prev_bystander_centroids: list[tuple[float, float]] = []
        if self.config.bystander_velocity_dilation_max > 0 and prev_bystander_masks:
            for pm in prev_bystander_masks:
                ys, xs = np.nonzero(pm)
                if ys.size > 0:
                    prev_bystander_centroids.append((float(xs.mean()), float(ys.mean())))

        current_bystander_masks: list[np.ndarray] = []
        current_selected_face_masks: list[np.ndarray] = []
        bystander_count = 0
        for idx, (hit, p_mask) in enumerate(person_hits):
            if idx in matched_set:
                if self.config.mask_background:
                    mask_areas.append(p_mask)
                continue
            bystander_count += 1
            if self.config.fail_closed_on_bystander_overlap and np.any(p_mask & target_union_mask):
                remaining_disjoint = [
                    other_mask
                    for other_idx, (_, other_mask) in enumerate(person_hits)
                    if other_idx not in matched_set and other_idx != idx
                ]
                self._record_overlap_bystanders(frame_id, [p_mask], remaining_disjoint)
                return self._opaque(
                    frame_id,
                    "bystander_overlap",
                    started=started,
                    yolo_ms=yolo_ms,
                    tracker_ms=tracker_ms,
                    priority_hit_count=len(priority_hits),
                    bystander_count=bystander_count,
                    target_area_px=effective_target_area_px,
                    tracker_score=tracker_score,
                )
            is_new_bystander = (
                self.config.bystander_entry_dilation > 0
                and not any(np.any(p_mask & prev) for prev in prev_bystander_masks)
            )
            if is_new_bystander:
                entry_mask = p_mask | boxes_to_mask((hit.bounds,), self.size)
                if bystander_entry_raw is None:
                    bystander_entry_raw = entry_mask.copy()
                else:
                    bystander_entry_raw |= entry_mask
            else:
                vel_extra = 0
                if prev_bystander_centroids:
                    ys, xs = np.nonzero(p_mask)
                    if ys.size > 0:
                        cx, cy = float(xs.mean()), float(ys.mean())
                        min_dist = min(((cx - px) ** 2 + (cy - py) ** 2) ** 0.5 for px, py in prev_bystander_centroids)
                        if min_dist >= 12.0:
                            vel_extra = min(self.config.bystander_velocity_dilation_max, int(min_dist // 6))
                if vel_extra > 0:
                    existing = bystander_velocity_raw.get(vel_extra)
                    bystander_velocity_raw[vel_extra] = p_mask.copy() if existing is None else (existing | p_mask)
                elif person_priority_raw is None:
                    person_priority_raw = p_mask.copy()
                else:
                    person_priority_raw |= p_mask
            current_bystander_masks.append(p_mask)
            protected_labels.append("bystander:person")

        selected_face_count = 0
        for hit, f_mask in face_hits:
            f_area = int(np.count_nonzero(f_mask))
            inter_eff = int(np.count_nonzero(f_mask & effective_allow_mask))
            inter_union = int(np.count_nonzero(f_mask & target_union_mask))
            if inter_union == 0:
                bystander_count += 1
                is_new_face = (
                    self.config.bystander_entry_dilation > 0
                    and not any(np.any(f_mask & prev) for prev in prev_bystander_masks)
                )
                if is_new_face:
                    entry_mask = f_mask | boxes_to_mask((hit.bounds,), self.size)
                    if bystander_entry_raw is None:
                        bystander_entry_raw = entry_mask.copy()
                    else:
                        bystander_entry_raw |= entry_mask
                elif person_priority_raw is None:
                    person_priority_raw = f_mask.copy()
                else:
                    person_priority_raw |= f_mask
                current_bystander_masks.append(f_mask)
                protected_labels.append("bystander:face")
            elif inter_eff > 0 and f_area > 0 and (inter_eff / f_area) >= self.config.selected_face_containment:
                selected_face_count += 1
                if selected_face_count > 1:
                    self._record_overlap_bystanders(frame_id, [f_mask], current_bystander_masks)
                    if self.config.localize_identity_hold and not self.config.mask_background and prompt is None:
                        return self._identity_hold(frame_id, image, yolo_result, started=started,
                                                   yolo_ms=yolo_ms, tracker_ms=tracker_ms)
                    return self._opaque(
                        frame_id,
                        "multiple_faces_on_target",
                        started=started,
                        yolo_ms=yolo_ms,
                        tracker_ms=tracker_ms,
                        priority_hit_count=len(priority_hits),
                        bystander_count=bystander_count + 1,
                        target_area_px=effective_target_area_px,
                        tracker_score=tracker_score,
                    )
                if self.config.protect_selected_face:
                    if selected_face_raw is None:
                        selected_face_raw = f_mask.copy()
                    else:
                        selected_face_raw |= f_mask
                    current_selected_face_masks.append(f_mask)
                    protected_labels.append("selected:face")
            else:
                if self.config.fail_closed_on_bystander_overlap:
                    self._record_overlap_bystanders(frame_id, [f_mask], current_bystander_masks)
                    return self._opaque(
                        frame_id,
                        "bystander_overlap",
                        started=started,
                        yolo_ms=yolo_ms,
                        tracker_ms=tracker_ms,
                        priority_hit_count=len(priority_hits),
                        bystander_count=bystander_count + 1,
                        target_area_px=effective_target_area_px,
                        tracker_score=tracker_score,
                    )
                if person_priority_raw is None:
                    person_priority_raw = f_mask.copy()
                else:
                    person_priority_raw |= f_mask
                current_bystander_masks.append(f_mask)
                protected_labels.append("bystander:face")

        current_priority_masks: list[np.ndarray] = []
        for hit, obj_mask in priority_hits:
            if object_priority_raw is None:
                object_priority_raw = obj_mask.copy()
            else:
                object_priority_raw |= obj_mask
            current_priority_masks.append(obj_mask)
            protected_labels.append(f"priority:{hit.label}")

        # Short-TTL transient bystander masks prevent brief 1..N frame detection dropouts from flashing bystanders.
        held_bystander_raw: np.ndarray | None = None
        if self.config.bystander_hold_frames > 0:
            next_held_bystanders: list[_HeldMaskEntry] = []
            for entry in self._held_bystanders:
                age = frame_id - entry.seen_frame_id
                if age <= 0 or age > self.config.bystander_hold_frames:
                    continue
                if any(np.any(entry.mask & cur) for cur in current_bystander_masks):
                    continue
                if (
                    entry.overlapped_target
                    and self.config.fail_closed_on_bystander_overlap
                    and np.any(entry.mask & target_union_mask)
                ):
                    next_held_bystanders.append(entry)
                    for cur in current_bystander_masks:
                        next_held_bystanders.append(_HeldMaskEntry(frame_id, cur.copy(), overlapped_target=False))
                    self._held_bystanders = next_held_bystanders
                    self._last_bystander_frame_id = frame_id
                    self._last_bystander_masks = tuple(m.copy() for m in current_bystander_masks)
                    return self._opaque(
                        frame_id,
                        "bystander_overlap",
                        started=started,
                        yolo_ms=yolo_ms,
                        tracker_ms=tracker_ms,
                        priority_hit_count=len(priority_hits),
                        bystander_count=bystander_count + 1,
                        target_area_px=effective_target_area_px,
                        tracker_score=tracker_score,
                    )
                next_held_bystanders.append(entry)
                if held_bystander_raw is None:
                    held_bystander_raw = entry.mask.copy()
                else:
                    held_bystander_raw |= entry.mask
            for cur in current_bystander_masks:
                next_held_bystanders.append(_HeldMaskEntry(frame_id, cur.copy(), overlapped_target=False))
            self._held_bystanders = next_held_bystanders
        else:
            self._held_bystanders.clear()
        self._last_bystander_frame_id = frame_id
        self._last_bystander_masks = tuple(m.copy() for m in current_bystander_masks)

        # Short-TTL transient priority object masks prevent 1..N frame QR/phone/card flicker exposure.
        held_priority_raw: np.ndarray | None = None
        if self.config.priority_hold_frames > 0:
            next_held_priority: list[_HeldMaskEntry] = []
            for entry in self._held_priority:
                age = frame_id - entry.seen_frame_id
                if age <= 0 or age > self.config.priority_hold_frames:
                    continue
                if any(np.any(entry.mask & cur) for cur in current_priority_masks):
                    continue
                next_held_priority.append(entry)
                if held_priority_raw is None:
                    held_priority_raw = entry.mask.copy()
                else:
                    held_priority_raw |= entry.mask
            for cur in current_priority_masks:
                next_held_priority.append(_HeldMaskEntry(frame_id, cur.copy(), overlapped_target=False))
            self._held_priority = next_held_priority
        else:
            self._held_priority.clear()

        if self.config.protect_selected_face and self.config.priority_hold_frames > 0:
            next_held_selected_faces: list[_HeldMaskEntry] = []
            for entry in self._held_selected_faces:
                age = frame_id - entry.seen_frame_id
                if age <= 0 or age > self.config.priority_hold_frames:
                    continue
                if any(np.any(entry.mask & cur) for cur in current_selected_face_masks):
                    continue
                next_held_selected_faces.append(entry)
                if selected_face_raw is None:
                    selected_face_raw = entry.mask.copy()
                else:
                    selected_face_raw |= entry.mask
                if "selected:face" not in protected_labels:
                    protected_labels.append("selected:face")
            for cur in current_selected_face_masks:
                next_held_selected_faces.append(_HeldMaskEntry(frame_id, cur.copy(), overlapped_target=False))
            self._held_selected_faces = next_held_selected_faces
        else:
            self._held_selected_faces.clear()

        bystander_union: np.ndarray | None = None
        if person_priority_raw is not None:
            bystander_union = dilate_mask(person_priority_raw, self.config.mask_dilation)
        for extra_radius, vel_mask in bystander_velocity_raw.items():
            dilated_vel = dilate_mask(vel_mask, self.config.mask_dilation + extra_radius)
            bystander_union = dilated_vel if bystander_union is None else (bystander_union | dilated_vel)
        if bystander_entry_raw is not None:
            dilated_entry = dilate_mask(
                bystander_entry_raw,
                self.config.mask_dilation + self.config.bystander_entry_dilation,
            )
            bystander_union = dilated_entry if bystander_union is None else (bystander_union | dilated_entry)
        if held_bystander_raw is not None:
            dilated_held = dilate_mask(
                held_bystander_raw,
                self.config.mask_dilation + self.config.bystander_hold_dilation,
            )
            bystander_union = dilated_held if bystander_union is None else (bystander_union | dilated_held)
            protected_labels.append("bystander:held")

        object_union: np.ndarray | None = None
        if object_priority_raw is not None:
            object_union = dilate_mask(object_priority_raw, self.config.priority_dilation)
        if held_priority_raw is not None:
            dilated_held_obj = dilate_mask(held_priority_raw, self.config.priority_dilation)
            object_union = dilated_held_obj if object_union is None else (object_union | dilated_held_obj)
            protected_labels.append("priority:held")
        if selected_face_raw is not None:
            dilated_face = dilate_mask(selected_face_raw, self.config.mask_dilation)
            object_union = dilated_face if object_union is None else (object_union | dilated_face)

        if bystander_union is not None:
            mask_areas.append(bystander_union)
            priority_areas.append(bystander_union)
        if object_union is not None:
            mask_areas.append(object_union)
            priority_areas.append(object_union)

        # Step 4: Compose final privacy mask (priority_areas strictly override allow_mask) and render.
        final_mask = compose_privacy_mask(
            mask_areas,
            allow_mask=effective_allow_mask,
            priority_areas=priority_areas,
            size=self.size,
        )
        eff_bystander_style = self.config.bystander_style or self.config.priority_style or self.config.style
        eff_object_style = self.config.object_style or self.config.priority_style or self.config.style

        bg_plate: Image | None = None
        if self._uses_invisibility():
            if self._clean_plate is None:
                self._clean_plate = CleanPlateBackground(
                    self.size,
                    ema_alpha=self.config.clean_plate_alpha,
                    inpaint_scale=self.config.clean_plate_inpaint_scale,
                    inpaint_radius=self.config.clean_plate_inpaint_radius,
                )
            target_guard = dilate_mask(
                target_union_mask,
                max(self.config.mask_dilation, self.config.clean_plate_exclude_dilation),
            )
            occupied_mask = final_mask | target_guard
            self._clean_plate.update(image, occupied_mask)
            invisible_union = np.zeros((height, width), dtype=bool)
            if bystander_union is not None and eff_bystander_style == "invisible":
                invisible_union |= bystander_union
            if object_union is not None and eff_object_style == "invisible":
                invisible_union |= object_union
            if np.any(invisible_union):
                bg_plate = self._clean_plate.render_background(
                    image,
                    invisible_union,
                    occupied_mask=occupied_mask,
                )

        if (
            self.config.style == "solid"
            and eff_bystander_style == "solid"
            and eff_object_style == "solid"
            and self.config.background_dilation == 0
            and self.config.feather == 0
        ):
            if self.config.mask_background:
                # Strict opaque-canvas reconstruction: open ONLY the verified, priority-cleared aperture.
                masked = np.empty((height, width, 3), dtype=np.uint8)
                masked[:, :] = self.config.opaque_color
                aperture = ~final_mask
                if np.any(aperture):
                    masked[aperture] = image[aperture]
                masked.setflags(write=False)
            else:
                # Clear-room mode: selected person + background remain bit-exact unchanged outside final_mask.
                masked = image.copy(order="C")
                if np.any(final_mask):
                    masked[final_mask] = self.config.opaque_color
                masked.setflags(write=False)
        else:
            masked = image.copy(order="C")
            if self.config.mask_background:
                base_mask = final_mask
                if bystander_union is not None:
                    base_mask = base_mask & ~bystander_union
                if object_union is not None:
                    base_mask = base_mask & ~object_union
                if np.any(base_mask):
                    masked = apply_pixel_mask(
                        masked,
                        base_mask,
                        style=self.config.style,
                        dilation=self.config.background_dilation,
                        feather=self.config.feather,
                        blur_ksize=self.config.blur_ksize,
                        pixel_size=self.config.pixel_size,
                        owned=True,
                        readonly=False,
                    )
            if bystander_union is not None and np.any(bystander_union):
                masked = apply_pixel_mask(
                    masked,
                    bystander_union,
                    style=eff_bystander_style,
                    dilation=self.config.background_dilation,
                    feather=0 if eff_bystander_style == "solid" else self.config.feather,
                    blur_ksize=self.config.blur_ksize,
                    pixel_size=self.config.pixel_size,
                    background=bg_plate if eff_bystander_style == "invisible" else None,
                    owned=True,
                    readonly=False,
                )
            if object_union is not None and np.any(object_union):
                masked = apply_pixel_mask(
                    masked,
                    object_union,
                    style=eff_object_style,
                    dilation=self.config.background_dilation,
                    feather=0 if eff_object_style == "solid" else self.config.feather,
                    blur_ksize=self.config.blur_ksize,
                    pixel_size=self.config.pixel_size,
                    background=bg_plate if eff_object_style == "invisible" else None,
                    owned=True,
                    readonly=False,
                )
            masked.setflags(write=False)
        mask_ms = (perf_counter() - mask_started) * 1000.0
        total_ms = (perf_counter() - started) * 1000.0
        masked_ratio = float(np.count_nonzero(final_mask)) / float(width * height)
        clean_plate_coverage = self._clean_plate.coverage if self._clean_plate is not None else 0.0

        if prompt is not None:
            self._target_selected = True
            if self.config.localize_identity_hold and not self.config.mask_background:
                self._room_reference = image.copy()
        self._last_confirmed_person = target_union_mask
        self._last_confirmed_frame_id = frame_id
        self._unconfirmed_streak = 0

        metrics = CameraMetrics(
            yolo_ms=yolo_ms,
            tracker_ms=tracker_ms,
            mask_ms=mask_ms,
            total_ms=total_ms,
            masked_ratio=masked_ratio,
            priority_hit_count=len(priority_hits),
            bystander_count=bystander_count,
            target_area_px=effective_target_area_px,
            tracker_score=tracker_score,
            tracker_backend=self._tracker_backend(),
            tracker_real_model=self._tracker_is_real(),
            yolo_real_model=self._detector_is_real(),
            clean_plate_coverage=clean_plate_coverage,
            face_enrolled=bool(getattr(self._tracker, "face_enrolled", False)),
            face_similarity=getattr(self._tracker, "last_face_similarity", None),
        )
        return CameraSafeOutput(
            image=masked,
            state=CameraFrameState.PROTECTED,
            frame_id=frame_id,
            opaque=False,
            reason="ok",
            metrics=metrics,
            protected_labels=tuple(protected_labels),
        )

    def select_target(self, frame_id: int, image: Image, prompt: TrackerPrompt) -> CameraSafeOutput:
        """Enroll the single allowed person and immediately return a masked or opaque-safe output."""
        started = perf_counter()
        self._target_selected = False
        self._unconfirmed_streak = 0
        self._clear_transient_masks()
        if not isinstance(prompt, TrackerPrompt):
            return self._opaque(frame_id if type(frame_id) is int else None, "invalid_prompt", started=started)
        header_err = self._validate_frame_header(frame_id, image, started)
        if header_err is not None:
            return header_err
        return self._run_pipeline(frame_id, image, prompt=prompt, started=started)

    def process_frame(self, frame_id: int, image: Image) -> CameraSafeOutput:
        """Process one headless camera frame and return ONLY an immutable masked or opaque-safe output."""
        started = perf_counter()
        header_err = self._validate_frame_header(frame_id, image, started)
        if header_err is not None:
            return header_err
        if not self._target_selected:
            return self._opaque(frame_id, "target_uninitialized", started=started)
        out = self._run_pipeline(frame_id, image, prompt=None, started=started)
        if out.opaque:
            self._record_unconfirmed_failure()
        return out
