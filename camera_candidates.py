"""Experimental lighter Phase 3 camera privacy tracker candidates and stale-mask guards.

Explicitly experimental (production defaults in `camera_privacy.py` and `sam2_tracker.py` remain unchanged).

Epistemic & safety boundaries:
- Neither spatial continuity nor Lab histogram continuity is biometric identity proof.
- Appearance histogram distance is strictly a fail-closed discontinuity VETO guard, never a
  positive identity claim and never used to override spatial/gap/overlap/reset rules.
- Single-candidate presence in a frame is NEVER assumed to prove the person is the enrolled target.
- Stale or delayed masks (frame_id != current_frame_id) are hard-rejected and can NEVER open raw pixels.
- Detector false negatives (missed objects or missed people) cannot be guaranteed zero-leakage.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite, sqrt
from time import perf_counter

import cv2
import numpy as np

from change_detection import Rectangle
from face_identity import (
    DEFAULT_FACE_MARGIN,
    DEFAULT_FACE_MATCH_THRESHOLD,
    DEFAULT_FACE_VETO_THRESHOLD,
    FaceIdentityVerifier,
)
from masking import boxes_to_mask, dilate_mask, require_image, require_mask
from ocr import Image
from sam2_tracker import (
    PersonTracker,
    TrackResult,
    TrackStatus,
    TrackerPrompt,
    _mask_to_prompt_box_and_point,
    seal_mask,
    validate_track_result,
)
from sensitive import intersection_area
from visual_yolo import YoloHit, YoloResult


def validate_fresh_mask(
    mask_frame_id: int | None,
    expected_frame_id: int,
    mask: np.ndarray | None,
    size: tuple[int, int],
) -> tuple[bool, str | None, np.ndarray | None]:
    """Fail-closed freshness guard: stale or delayed masks can NEVER open raw pixels."""
    if type(expected_frame_id) is not int or expected_frame_id <= 0:
        return False, "invalid_expected_frame_id", None
    if type(mask_frame_id) is not int or mask_frame_id != expected_frame_id:
        return False, "stale_mask_frame_mismatch", None
    if mask is None:
        return False, "missing_mask", None
    try:
        sealed = seal_mask(mask, size)
    except ValueError:
        return False, "invalid_mask", None
    if not np.any(sealed):
        return False, "empty_mask", None
    return True, None, sealed


def _box_iou(first: Rectangle, second: Rectangle) -> float:
    inter = intersection_area(first, second)
    if inter <= 0:
        return 0.0
    union = first[2] * first[3] + second[2] * second[3] - inter
    return inter / union if union > 0 else 0.0


def _mask_iou(first: np.ndarray, second: np.ndarray) -> float:
    inter = int(np.count_nonzero(first & second))
    if inter == 0:
        return 0.0
    union = int(np.count_nonzero(first | second))
    return inter / union if union > 0 else 0.0


def _mask_centroid(mask: np.ndarray) -> tuple[float, float] | None:
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def _erode_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.erode(mask.astype(np.uint8), kernel).astype(bool)


def _compute_lab_histogram(image: Image, mask: np.ndarray) -> np.ndarray | None:
    """Compute a normalized 3D Lab histogram inside the person mask (veto-only anomaly feature)."""
    area = int(np.count_nonzero(mask))
    if area < 16:
        return None
    # Slightly erode larger masks so border background pixels do not dominate the appearance veto.
    sample_mask = mask
    if area >= 256:
        eroded = _erode_mask(mask, 2)
        if int(np.count_nonzero(eroded)) >= 64:
            sample_mask = eroded
    ys, xs = np.nonzero(sample_mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop_bgr = image[y0:y1, x0:x1]
    crop_mask = (sample_mask[y0:y1, x0:x1].astype(np.uint8)) * 255
    crop_lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2Lab)
    hist = cv2.calcHist([crop_lab], [0, 1, 2], crop_mask, [8, 8, 8], [0, 256, 0, 256, 0, 256])
    total = float(hist.sum())
    if not isfinite(total) or total <= 0.0:
        return None
    hist /= total
    return hist.astype(np.float32, copy=False)


def _bhattacharyya_distance(first: np.ndarray, second: np.ndarray) -> float:
    dist = float(cv2.compareHist(first, second, cv2.HISTCMP_BHATTACHARYYA))
    if not isfinite(dist):
        return 1.0
    return max(0.0, min(1.0, dist))


def _prompt_matches_person(
    prompt: TrackerPrompt,
    hit: YoloHit,
    mask: np.ndarray,
    size: tuple[int, int],
    *,
    min_box_iou: float,
    min_box_cover: float,
) -> tuple[bool, float]:
    score = 0.0
    if prompt.box is not None:
        pb = prompt.box
        p_box_mask = boxes_to_mask((pb,), size)
        p_area = int(np.count_nonzero(p_box_mask))
        m_area = int(np.count_nonzero(mask))
        inter = int(np.count_nonzero(mask & p_box_mask))
        if inter == 0 or p_area == 0 or m_area == 0:
            return False, 0.0
        b_iou = _box_iou(pb, hit.bounds)
        m_iou = inter / (p_area + m_area - inter)
        cover_prompt = inter / p_area
        cover_mask = inter / m_area
        if not (
            b_iou >= min_box_iou
            or m_iou >= min_box_iou
            or (cover_prompt >= min_box_cover and cover_mask >= min_box_cover)
        ):
            return False, 0.0
        score = max(b_iou, m_iou)

    if prompt.points:
        pos_total = 0
        pos_inside = 0
        for (px, py), label in zip(prompt.points, prompt.point_labels):
            inside = bool(mask[py, px])
            if label == 1:
                pos_total += 1
                if inside:
                    pos_inside += 1
            elif label == 0 and inside:
                return False, 0.0
        if pos_total > 0 and pos_inside == 0:
            return False, 0.0
        score = max(score, pos_inside / max(1, pos_total))

    return True, score


@dataclass(frozen=True)
class YoloInstanceTrackerConfig:
    """Configuration for experimental per-frame YOLO person instance mask tracking."""

    min_score: float = 0.40
    min_area_px: int = 64
    require_instance_mask: bool = True
    allow_erosion_px: int = 0
    prompt_match_iou: float = 0.25
    prompt_match_cover: float = 0.45
    min_continuity_iou: float = 0.25
    min_box_continuity_iou: float = 0.25
    max_centroid_shift_ratio: float = 0.55
    min_area_ratio: float = 0.55
    max_area_ratio: float = 1.85
    max_frame_gap: int = 1
    bystander_proximity_px: int = 4
    competing_candidate_iou: float = 0.05
    enable_appearance_veto: bool = True
    max_appearance_step_distance: float = 0.45
    max_appearance_anchor_distance: float = 0.55
    allow_bystander_overlap: bool = False
    verify_identity_on_overlap: bool = False
    face_match_threshold: float = DEFAULT_FACE_MATCH_THRESHOLD
    face_veto_threshold: float = DEFAULT_FACE_VETO_THRESHOLD
    face_disambiguation_margin: float = DEFAULT_FACE_MARGIN
    face_verify_interval: int = 3

    def __post_init__(self) -> None:
        if not (0.0 <= self.min_score <= 1.0):
            raise ValueError("min_score [0, 1] aralığında olmalı.")
        if type(self.min_area_px) is not int or self.min_area_px < 1:
            raise ValueError("min_area_px pozitif tam sayı olmalı.")
        if type(self.allow_erosion_px) is not int or self.allow_erosion_px < 0:
            raise ValueError("allow_erosion_px negatif olamaz.")
        if not (0.0 < self.prompt_match_iou <= 1.0) or not (0.0 < self.prompt_match_cover <= 1.0):
            raise ValueError("prompt eşleşme eşikleri (0, 1] aralığında olmalı.")
        if not (0.0 < self.min_continuity_iou <= 1.0) or not (0.0 < self.min_box_continuity_iou <= 1.0):
            raise ValueError("süreklilik IoU eşikleri (0, 1] aralığında olmalı.")
        if not isfinite(self.max_centroid_shift_ratio) or self.max_centroid_shift_ratio <= 0.0:
            raise ValueError("max_centroid_shift_ratio pozitif olmalı.")
        if not (0.0 < self.min_area_ratio <= 1.0) or self.max_area_ratio < 1.0:
            raise ValueError("alan oran sınırları geçersiz.")
        if type(self.max_frame_gap) is not int or self.max_frame_gap < 1:
            raise ValueError("max_frame_gap en az 1 olmalı.")
        if type(self.bystander_proximity_px) is not int or self.bystander_proximity_px < 0:
            raise ValueError("bystander_proximity_px negatif olamaz.")
        if not (0.0 <= self.competing_candidate_iou <= 1.0):
            raise ValueError("competing_candidate_iou [0, 1] aralığında olmalı.")
        if not (0.0 < self.max_appearance_step_distance <= 1.0) or not (0.0 < self.max_appearance_anchor_distance <= 1.0):
            raise ValueError("görünüm veto eşikleri (0, 1] aralığında olmalı.")


class YoloInstancePersonTracker:
    """Experimental lighter candidate: per-frame YOLO person instance mask with strict fail-closed verification.

    - Consumes the already-validated current-frame `YoloResult` (zero duplicate detector calls).
    - Emits ONLY fresh current-frame instance masks; stale/previous masks NEVER open raw pixels.
    - Never relies on single-candidate assumption: enforces strict frame-gap, IoU, centroid shift,
      area ratio, bystander proximity, and veto-only visual discontinuity checks.
    - Eliminates recursive SAM2 self-prompt mask shrinkage in crowds.
    """

    backend_name = "experimental_yolo_instance_verified"

    def __init__(
        self,
        config: YoloInstanceTrackerConfig = YoloInstanceTrackerConfig(),
        *,
        is_real_model: bool = True,
        face_verifier: FaceIdentityVerifier | None = None,
    ) -> None:
        self.config = config
        self.is_real_model = bool(is_real_model)
        self._face_verifier = face_verifier
        self._last_mask: np.ndarray | None = None
        self._last_box: Rectangle | None = None
        self._last_centroid: tuple[float, float] | None = None
        self._last_area: int = 0
        self._last_size: tuple[int, int] | None = None
        self._last_confirmed_frame_id: int | None = None
        self._anchor_hist: np.ndarray | None = None
        self._prev_hist: np.ndarray | None = None
        self.last_diagnostic_reason: str | None = None
        self.last_appearance_step_dist: float | None = None
        self.last_appearance_anchor_dist: float | None = None
        self.last_matched_yolo_score: float = 0.0
        self.last_area_ratio: float = 1.0
        self.last_face_similarity: float | None = None
        self.face_enrolled: bool = False
        self._face_check_counter: int = 0
        self._needs_face_recheck = False
        self.last_overlap = False

    def reset(self) -> None:
        self._last_mask = None
        self._last_box = None
        self._last_centroid = None
        self._last_area = 0
        self._last_size = None
        self._last_confirmed_frame_id = None
        self._anchor_hist = None
        self._prev_hist = None
        self.last_diagnostic_reason = None
        self.last_appearance_step_dist = None
        self.last_appearance_anchor_dist = None
        self.last_matched_yolo_score = 0.0
        self.last_area_ratio = 1.0
        self.last_face_similarity = None
        self.face_enrolled = False
        self._face_check_counter = 0
        self._needs_face_recheck = False
        self.last_overlap = False
        if self._face_verifier is not None:
            self._face_verifier.reset()

    def _try_face_reidentify(
        self,
        image: Image,
        persons: list[tuple[YoloHit, np.ndarray]],
        *,
        allowed_indices: set[int] | None = None,
    ) -> tuple[int, float] | None:
        if self._face_verifier is None or not self.face_enrolled or not persons:
            return None
        embeddings = self._face_verifier.extract_embeddings_for_persons(image, persons)
        if not embeddings:
            return None
        scored: list[tuple[int, float]] = []
        for idx, emb in embeddings.items():
            if allowed_indices is not None and idx not in allowed_indices:
                continue
            sim = self._face_verifier.similarity(emb)
            scored.append((idx, sim))
        if not scored:
            return None
        scored.sort(key=lambda item: item[1], reverse=True)
        best_idx, best_sim = scored[0]
        if best_sim < self.config.face_match_threshold:
            return None
        if len(scored) > 1 and best_sim < scored[1][1] + self.config.face_disambiguation_margin:
            return None
        return best_idx, best_sim

    def select_target(self, frame_id: int, image: Image, prompt: TrackerPrompt) -> TrackResult:
        # Cannot operate safely without validated current-frame YOLO detections.
        size = image.shape[1::-1]
        self.reset()
        self.last_diagnostic_reason = "missing_yolo_context"
        return TrackResult(
            frame_id=frame_id,
            size=size,
            status=TrackStatus.FAILED,
            backend=self.backend_name,
            real_model=self.is_real_model,
            error="YoloInstancePersonTracker requires validated YoloResult.",
        )

    def track(self, frame_id: int, image: Image) -> TrackResult:
        size = image.shape[1::-1]
        self.last_diagnostic_reason = "missing_yolo_context"
        return TrackResult(
            frame_id=frame_id,
            size=size,
            status=TrackStatus.FAILED,
            backend=self.backend_name,
            real_model=self.is_real_model,
            error="YoloInstancePersonTracker requires validated YoloResult.",
        )

    def _extract_person_masks(
        self,
        yolo_result: YoloResult,
        frame_id: int,
        size: tuple[int, int],
    ) -> tuple[bool, str | None, list[tuple[YoloHit, np.ndarray]]]:
        if not isinstance(yolo_result, YoloResult):
            return False, "yolo_invalid", []
        if type(yolo_result.frame_id) is not int or yolo_result.frame_id != frame_id:
            return False, "stale_yolo_frame_mismatch", []
        if yolo_result.size != size or yolo_result.error is not None:
            return False, "yolo_invalid", []

        persons: list[tuple[YoloHit, np.ndarray]] = []
        for hit in yolo_result.hits:
            if hit.label != "person":
                continue
            if hit.mask is not None:
                try:
                    require_mask(hit.mask, size)
                except ValueError:
                    return False, "invalid_mask", []
                if np.any(hit.mask):
                    # Avoid redundant full-frame copies for already-sealed read-only YOLO masks.
                    mask_ref = hit.mask if not hit.mask.flags.writeable else seal_mask(hit.mask, size)
                    persons.append((hit, mask_ref))
                    continue
            if not self.config.require_instance_mask:
                fallback = boxes_to_mask((hit.bounds,), size)
                fallback.setflags(write=False)
                persons.append((hit, fallback))
        return True, None, persons

    def _has_bystander_proximity(
        self,
        chosen_idx: int,
        chosen_mask: np.ndarray,
        persons: list[tuple[YoloHit, np.ndarray]],
    ) -> bool:
        if len(persons) <= 1:
            return False
        halo = (
            dilate_mask(chosen_mask, self.config.bystander_proximity_px)
            if self.config.bystander_proximity_px > 0
            else chosen_mask
        )
        for idx, (_, other_mask) in enumerate(persons):
            if idx == chosen_idx:
                continue
            if np.any(halo & other_mask):
                return True
        return False

    def _finalize_allow_mask(self, raw_mask: np.ndarray, size: tuple[int, int]) -> np.ndarray | None:
        if self.config.allow_erosion_px > 0:
            eroded = _erode_mask(raw_mask, self.config.allow_erosion_px)
            if int(np.count_nonzero(eroded)) < self.config.min_area_px:
                return None
            return seal_mask(eroded, size)
        return seal_mask(raw_mask, size)

    def select_target_with_yolo(
        self,
        frame_id: int,
        image: Image,
        prompt: TrackerPrompt,
        yolo_result: YoloResult,
    ) -> TrackResult:
        started = perf_counter()
        size = image.shape[1::-1]
        require_image(image, size)
        prompt.validate_for_size(size)
        self.reset()

        ok, err, persons = self._extract_person_masks(yolo_result, frame_id, size)
        if not ok:
            self.last_diagnostic_reason = err
            return TrackResult(
                frame_id=frame_id,
                size=size,
                status=TrackStatus.FAILED,
                elapsed_ms=(perf_counter() - started) * 1000.0,
                backend=self.backend_name,
                real_model=self.is_real_model,
                error=err,
            )

        matched: list[tuple[int, float]] = []
        for idx, (hit, p_mask) in enumerate(persons):
            if hit.score < self.config.min_score:
                continue
            is_match, match_score = _prompt_matches_person(
                prompt,
                hit,
                p_mask,
                size,
                min_box_iou=self.config.prompt_match_iou,
                min_box_cover=self.config.prompt_match_cover,
            )
            if is_match:
                matched.append((idx, match_score))

        if len(matched) == 0:
            self.last_diagnostic_reason = "enroll_no_matching_person_mask"
            return TrackResult(
                frame_id=frame_id,
                size=size,
                status=TrackStatus.LOST,
                elapsed_ms=(perf_counter() - started) * 1000.0,
                backend=self.backend_name,
                real_model=self.is_real_model,
            )

        if len(matched) > 1:
            self.last_diagnostic_reason = "enroll_ambiguous_multiple_persons"
            return TrackResult(
                frame_id=frame_id,
                size=size,
                status=TrackStatus.AMBIGUOUS,
                elapsed_ms=(perf_counter() - started) * 1000.0,
                backend=self.backend_name,
                real_model=self.is_real_model,
            )

        chosen_idx = matched[0][0]
        chosen_hit, chosen_mask = persons[chosen_idx]
        if not self.config.allow_bystander_overlap and self._has_bystander_proximity(chosen_idx, chosen_mask, persons):
            self.last_diagnostic_reason = "bystander_proximity_ambiguity"
            return TrackResult(
                frame_id=frame_id,
                size=size,
                status=TrackStatus.AMBIGUOUS,
                score=float(chosen_hit.score),
                elapsed_ms=(perf_counter() - started) * 1000.0,
                backend=self.backend_name,
                real_model=self.is_real_model,
            )

        # Biometric face swap veto & opportunistic late enrollment.
        if self._face_verifier is not None:
            if self.face_enrolled:
                if face_reid_sim is not None:
                    self.last_face_similarity = face_reid_sim
                else:
                    self._face_check_counter += 1
                    if len(persons) > 1 or (self._face_check_counter % max(1, self.config.face_verify_interval) == 0):
                        embeddings = self._face_verifier.extract_embeddings_for_persons(image, persons)
                        if chosen_idx in embeddings:
                            emb = embeddings[chosen_idx]
                            sim = self._face_verifier.similarity(emb)
                            self.last_face_similarity = sim
                            if sim < self.config.face_veto_threshold:
                                self.last_diagnostic_reason = "face_identity_mismatch"
                                return TrackResult(
                                    frame_id=frame_id,
                                    size=size,
                                    status=TrackStatus.AMBIGUOUS,
                                    score=float(chosen_hit.score),
                                    elapsed_ms=(perf_counter() - started) * 1000.0,
                                    backend=self.backend_name,
                                    real_model=self.is_real_model,
                                )
                            if len(persons) == 1:
                                update_fn = getattr(self._face_verifier, "update_gallery", None)
                                if callable(update_fn):
                                    update_fn(emb)
            elif self._face_verifier.available and len(persons) == 1:
                if self._face_verifier.enroll_from_mask(image, chosen_mask):
                    self.face_enrolled = True
                    self.last_face_similarity = 1.0

        allow_mask = self._finalize_allow_mask(chosen_mask, size)
        if allow_mask is None:
            self.last_diagnostic_reason = "enroll_mask_too_small"
            return TrackResult(
                frame_id=frame_id,
                size=size,
                status=TrackStatus.LOST,
                elapsed_ms=(perf_counter() - started) * 1000.0,
                backend=self.backend_name,
                real_model=self.is_real_model,
            )

        area = int(np.count_nonzero(chosen_mask))
        centroid = _mask_centroid(chosen_mask)
        if area < self.config.min_area_px or centroid is None:
            self.last_diagnostic_reason = "enroll_mask_too_small"
            return TrackResult(
                frame_id=frame_id,
                size=size,
                status=TrackStatus.LOST,
                elapsed_ms=(perf_counter() - started) * 1000.0,
                backend=self.backend_name,
                real_model=self.is_real_model,
            )

        hist = _compute_lab_histogram(image, chosen_mask) if self.config.enable_appearance_veto else None
        self._last_mask = chosen_mask
        self._last_box = chosen_hit.bounds
        self._last_centroid = centroid
        self._last_area = area
        self._last_size = size
        self._last_confirmed_frame_id = frame_id
        self._anchor_hist = hist
        self._prev_hist = hist
        self.last_diagnostic_reason = "ok"
        self.last_appearance_step_dist = 0.0 if hist is not None else None
        self.last_appearance_anchor_dist = 0.0 if hist is not None else None
        self.last_matched_yolo_score = float(chosen_hit.score)
        self.last_area_ratio = 1.0
        if self._face_verifier is not None and self._face_verifier.available:
            self.face_enrolled = self._face_verifier.enroll_from_mask(image, chosen_mask)
            self.last_face_similarity = 1.0 if self.face_enrolled else None

        return TrackResult(
            frame_id=frame_id,
            size=size,
            status=TrackStatus.TRACKED,
            mask=allow_mask,
            score=float(chosen_hit.score),
            elapsed_ms=(perf_counter() - started) * 1000.0,
            backend=self.backend_name,
            real_model=self.is_real_model,
        )

    def track_with_yolo(
        self,
        frame_id: int,
        image: Image,
        yolo_result: YoloResult,
    ) -> TrackResult:
        started = perf_counter()
        size = image.shape[1::-1]
        require_image(image, size)
        self.last_overlap = False
        if (
            self._last_mask is None
            or self._last_box is None
            or self._last_centroid is None
            or self._last_confirmed_frame_id is None
            or self._last_size != size
        ):
            self.last_diagnostic_reason = "uninitialized"
            return TrackResult(
                frame_id=frame_id,
                size=size,
                status=TrackStatus.UNINITIALIZED,
                elapsed_ms=(perf_counter() - started) * 1000.0,
                backend=self.backend_name,
                real_model=self.is_real_model,
            )

        # Reject frame gaps larger than configured limit (prevents blind re-lock after occlusion/loss).
        frame_gap = frame_id - self._last_confirmed_frame_id
        if frame_gap <= 0:
            self.last_diagnostic_reason = "stale_frame_gap"
            return TrackResult(
                frame_id=frame_id,
                size=size,
                status=TrackStatus.FAILED,
                elapsed_ms=(perf_counter() - started) * 1000.0,
                backend=self.backend_name,
                real_model=self.is_real_model,
                error="stale_frame_id",
            )
        can_face_reid = (
            self.config.allow_bystander_overlap
            and self._face_verifier is not None
            and self.face_enrolled
        )
        gap_exceeded = frame_gap > self.config.max_frame_gap
        if gap_exceeded and not can_face_reid:
            self.last_diagnostic_reason = "frame_gap_exceeded_reselect_required"
            return TrackResult(
                frame_id=frame_id,
                size=size,
                status=TrackStatus.LOST,
                elapsed_ms=(perf_counter() - started) * 1000.0,
                backend=self.backend_name,
                real_model=self.is_real_model,
            )

        ok, err, persons = self._extract_person_masks(yolo_result, frame_id, size)
        if not ok:
            self.last_diagnostic_reason = err
            return TrackResult(
                frame_id=frame_id,
                size=size,
                status=TrackStatus.FAILED,
                elapsed_ms=(perf_counter() - started) * 1000.0,
                backend=self.backend_name,
                real_model=self.is_real_model,
                error=err,
            )

        if not persons:
            self.last_diagnostic_reason = "no_person_mask_detected"
            return TrackResult(
                frame_id=frame_id,
                size=size,
                status=TrackStatus.LOST,
                elapsed_ms=(perf_counter() - started) * 1000.0,
                backend=self.backend_name,
                real_model=self.is_real_model,
            )

        if gap_exceeded and can_face_reid:
            reid = self._try_face_reidentify(image, persons)
            if reid is None:
                self.last_diagnostic_reason = "frame_gap_exceeded_reselect_required"
                return TrackResult(
                    frame_id=frame_id,
                    size=size,
                    status=TrackStatus.LOST,
                    elapsed_ms=(perf_counter() - started) * 1000.0,
                    backend=self.backend_name,
                    real_model=self.is_real_model,
                )
            chosen_idx, face_sim = reid
            chosen_hit, chosen_mask = persons[chosen_idx]
            allow_mask = self._finalize_allow_mask(chosen_mask, size)
            centroid = _mask_centroid(chosen_mask)
            area = int(np.count_nonzero(chosen_mask))
            if allow_mask is None or centroid is None or area < self.config.min_area_px:
                self.last_diagnostic_reason = "eroded_mask_too_small"
                return TrackResult(
                    frame_id=frame_id,
                    size=size,
                    status=TrackStatus.LOST,
                    elapsed_ms=(perf_counter() - started) * 1000.0,
                    backend=self.backend_name,
                    real_model=self.is_real_model,
                )
            curr_hist = _compute_lab_histogram(image, chosen_mask) if self.config.enable_appearance_veto else None
            prev_area = max(1, self._last_area)
            self._last_mask = chosen_mask
            self._last_box = chosen_hit.bounds
            self._last_centroid = centroid
            self._last_area = area
            self._last_confirmed_frame_id = frame_id
            if curr_hist is not None:
                self._prev_hist = curr_hist
            self.last_face_similarity = face_sim
            self.last_diagnostic_reason = "face_reidentified"
            self.last_matched_yolo_score = float(chosen_hit.score)
            self.last_area_ratio = area / prev_area
            return TrackResult(
                frame_id=frame_id,
                size=size,
                status=TrackStatus.TRACKED,
                mask=allow_mask,
                score=float(chosen_hit.score),
                elapsed_ms=(perf_counter() - started) * 1000.0,
                backend=self.backend_name,
                real_model=self.is_real_model,
            )

        prev_scale = max(16.0, sqrt(float(self._last_area)))
        plausible: list[tuple[int, float, float, float, tuple[float, float], int]] = []
        overlapping_prev_indices: list[int] = []

        for idx, (hit, p_mask) in enumerate(persons):
            m_iou = _mask_iou(p_mask, self._last_mask)
            b_iou = _box_iou(hit.bounds, self._last_box)
            if m_iou >= self.config.competing_candidate_iou or b_iou >= max(0.15, self.config.competing_candidate_iou):
                overlapping_prev_indices.append(idx)

            if hit.score < self.config.min_score:
                continue
            # Check continuity overlap before computing expensive full-frame centroid/area scans.
            if not (m_iou >= self.config.min_continuity_iou or b_iou >= self.config.min_box_continuity_iou):
                continue
            area = int(np.count_nonzero(p_mask))
            if area < self.config.min_area_px:
                continue
            area_ratio = area / max(1, self._last_area)
            if not (self.config.min_area_ratio <= area_ratio <= self.config.max_area_ratio):
                continue
            centroid = _mask_centroid(p_mask)
            if centroid is None:
                continue

            shift_px = hypot(centroid[0] - self._last_centroid[0], centroid[1] - self._last_centroid[1])
            shift_ratio = shift_px / prev_scale

            # Strict geometric continuity: NEVER accept a single candidate just because it is alone.
            if shift_ratio > self.config.max_centroid_shift_ratio:
                continue
            plausible.append((idx, m_iou, b_iou, area_ratio, centroid, area))

        face_reid_sim: float | None = None
        if len(plausible) == 0:
            if can_face_reid:
                reid = self._try_face_reidentify(image, persons)
                if reid is not None:
                    chosen_idx, face_reid_sim = reid
                    chosen_hit, chosen_mask = persons[chosen_idx]
                    centroid = _mask_centroid(chosen_mask)
                    area = int(np.count_nonzero(chosen_mask))
                    if centroid is not None and area >= self.config.min_area_px:
                        plausible = [(
                            chosen_idx,
                            _mask_iou(chosen_mask, self._last_mask),
                            _box_iou(chosen_hit.bounds, self._last_box),
                            area / max(1, self._last_area),
                            centroid,
                            area,
                        )]
            if len(plausible) == 0:
                self.last_diagnostic_reason = "continuity_lost_or_jump"
                return TrackResult(
                    frame_id=frame_id,
                    size=size,
                    status=TrackStatus.LOST,
                    elapsed_ms=(perf_counter() - started) * 1000.0,
                    backend=self.backend_name,
                    real_model=self.is_real_model,
                )

        if self.config.verify_identity_on_overlap and (len(plausible) > 1 or len(overlapping_prev_indices) > 1):
            self._needs_face_recheck = True
            self.last_overlap = True
        if self.config.allow_bystander_overlap:
            if len(plausible) > 1:
                face_pick = None
                if can_face_reid:
                    allowed_ids = {item[0] for item in plausible}
                    face_pick = self._try_face_reidentify(image, persons, allowed_indices=allowed_ids)
                if face_pick is not None:
                    picked_idx, face_reid_sim = face_pick
                    plausible = [item for item in plausible if item[0] == picked_idx]
                else:
                    ranked = sorted(plausible, key=lambda item: item[1] + 0.5 * item[2], reverse=True)
                    best_rank = ranked[0][1] + 0.5 * ranked[0][2]
                    second_rank = ranked[1][1] + 0.5 * ranked[1][2]
                    if best_rank < second_rank + 0.15:
                        self.last_diagnostic_reason = "competing_person_candidates"
                        return TrackResult(
                            frame_id=frame_id,
                            size=size,
                            status=TrackStatus.AMBIGUOUS,
                            elapsed_ms=(perf_counter() - started) * 1000.0,
                            backend=self.backend_name,
                            real_model=self.is_real_model,
                        )
                    plausible = [ranked[0]]
        elif len(plausible) > 1 or len(overlapping_prev_indices) > 1:
            self.last_diagnostic_reason = "competing_person_candidates"
            return TrackResult(
                frame_id=frame_id,
                size=size,
                status=TrackStatus.AMBIGUOUS,
                elapsed_ms=(perf_counter() - started) * 1000.0,
                backend=self.backend_name,
                real_model=self.is_real_model,
            )

        chosen_idx, _m_iou, _b_iou, area_ratio, centroid, area = plausible[0]
        chosen_hit, chosen_mask = persons[chosen_idx]
        if self.config.verify_identity_on_overlap:
            self.last_overlap = self._has_bystander_proximity(chosen_idx, chosen_mask, persons)
            if self.last_overlap:
                self._needs_face_recheck = True
            # Pose and a brief detector miss can change a lone person's mask.
            # Keep the geometry and appearance checks below, and require face
            # confirmation after competing detections or weaker reacquisition.
            strong_solo_continuity = (len(persons) == 1 and max(_m_iou, _b_iou) >= .60
                                      and frame_gap <= 2)
            requires_confirmation = (self._needs_face_recheck or self.last_overlap
                                     or (frame_gap > 1 and not strong_solo_continuity))
            if requires_confirmation:
                # Preserve the last confirmed reference while identities overlap.
                # SAM2 refines a contour only after local identity verification.
                verified = self._try_face_reidentify(image, persons) if can_face_reid else None
                if verified is None or verified[0] != chosen_idx:
                    self.last_diagnostic_reason = "overlap_identity_unconfirmed"
                    return TrackResult(frame_id=frame_id, size=size, status=TrackStatus.AMBIGUOUS,
                                       elapsed_ms=(perf_counter() - started) * 1000.0,
                                       backend=self.backend_name, real_model=self.is_real_model)
                face_reid_sim = verified[1]

        if not self.config.allow_bystander_overlap and self._has_bystander_proximity(chosen_idx, chosen_mask, persons):
            self.last_diagnostic_reason = "bystander_proximity_ambiguity"
            return TrackResult(
                frame_id=frame_id,
                size=size,
                status=TrackStatus.AMBIGUOUS,
                score=float(chosen_hit.score),
                elapsed_ms=(perf_counter() - started) * 1000.0,
                backend=self.backend_name,
                real_model=self.is_real_model,
            )

        # Veto-only visual discontinuity guard (NOT identity proof; only rejects abrupt swaps).
        curr_hist = _compute_lab_histogram(image, chosen_mask) if self.config.enable_appearance_veto else None
        if self.config.enable_appearance_veto and curr_hist is not None:
            step_dist = (
                _bhattacharyya_distance(self._prev_hist, curr_hist)
                if self._prev_hist is not None
                else 0.0
            )
            anchor_dist = (
                _bhattacharyya_distance(self._anchor_hist, curr_hist)
                if self._anchor_hist is not None
                else 0.0
            )
            self.last_appearance_step_dist = step_dist
            self.last_appearance_anchor_dist = anchor_dist
            if (
                step_dist > self.config.max_appearance_step_distance
                or anchor_dist > self.config.max_appearance_anchor_distance
            ):
                self.last_diagnostic_reason = "appearance_discontinuity_veto"
                return TrackResult(
                    frame_id=frame_id,
                    size=size,
                    status=TrackStatus.AMBIGUOUS,
                    score=float(chosen_hit.score),
                    elapsed_ms=(perf_counter() - started) * 1000.0,
                    backend=self.backend_name,
                    real_model=self.is_real_model,
                )

        # Biometric face swap veto & opportunistic late enrollment.
        if self._face_verifier is not None:
            if self.face_enrolled:
                if face_reid_sim is not None:
                    self.last_face_similarity = face_reid_sim
                else:
                    self._face_check_counter += 1
                    if len(persons) > 1 or (self._face_check_counter % max(1, self.config.face_verify_interval) == 0):
                        embeddings = self._face_verifier.extract_embeddings_for_persons(image, persons)
                        if chosen_idx in embeddings:
                            emb = embeddings[chosen_idx]
                            sim = self._face_verifier.similarity(emb)
                            self.last_face_similarity = sim
                            if sim < self.config.face_veto_threshold:
                                self.last_diagnostic_reason = "face_identity_mismatch"
                                return TrackResult(
                                    frame_id=frame_id,
                                    size=size,
                                    status=TrackStatus.AMBIGUOUS,
                                    score=float(chosen_hit.score),
                                    elapsed_ms=(perf_counter() - started) * 1000.0,
                                    backend=self.backend_name,
                                    real_model=self.is_real_model,
                                )
                            if len(persons) == 1:
                                update_fn = getattr(self._face_verifier, "update_gallery", None)
                                if callable(update_fn):
                                    update_fn(emb)
            elif self._face_verifier.available and len(persons) == 1:
                if self._face_verifier.enroll_from_mask(image, chosen_mask):
                    self.face_enrolled = True
                    self.last_face_similarity = 1.0

        allow_mask = self._finalize_allow_mask(chosen_mask, size)
        if allow_mask is None:
            self.last_diagnostic_reason = "eroded_mask_too_small"
            return TrackResult(
                frame_id=frame_id,
                size=size,
                status=TrackStatus.LOST,
                elapsed_ms=(perf_counter() - started) * 1000.0,
                backend=self.backend_name,
                real_model=self.is_real_model,
            )

        # Update confirmed reference state strictly on current-frame verified mask.
        self._last_mask = chosen_mask
        self._last_box = chosen_hit.bounds
        self._last_centroid = centroid
        self._last_area = area
        self._last_confirmed_frame_id = frame_id
        self._needs_face_recheck = self.last_overlap
        if curr_hist is not None:
            self._prev_hist = curr_hist
        self.last_diagnostic_reason = "ok"
        self.last_matched_yolo_score = float(chosen_hit.score)
        self.last_area_ratio = float(area_ratio)

        return TrackResult(
            frame_id=frame_id,
            size=size,
            status=TrackStatus.TRACKED,
            mask=allow_mask,
            score=float(chosen_hit.score),
            elapsed_ms=(perf_counter() - started) * 1000.0,
            backend=self.backend_name,
            real_model=self.is_real_model,
        )


@dataclass(frozen=True)
class HybridSam2RefreshConfig:
    """Configuration for controlled optional synchronous SAM2 refresh over YOLO-primary tracking."""

    refresh_on_enroll: bool = True
    refresh_interval: int = 30
    trigger_on_low_yolo_score: float = 0.55
    trigger_on_area_change_ratio: float = 1.30
    min_refresh_cooldown: int = 5
    min_sam2_yolo_iou: float = 0.45
    min_sam2_score: float = 0.50
    min_refined_area_px: int = 64
    optional_refinement: bool = False

    def __post_init__(self) -> None:
        if type(self.refresh_interval) is not int or self.refresh_interval < 0:
            raise ValueError("refresh_interval sıfır veya pozitif tam sayı olmalı.")
        if not (0.0 <= self.trigger_on_low_yolo_score <= 1.0):
            raise ValueError("trigger_on_low_yolo_score [0, 1] aralığında olmalı.")
        if not isfinite(self.trigger_on_area_change_ratio) or self.trigger_on_area_change_ratio < 1.0:
            raise ValueError("trigger_on_area_change_ratio en az 1.0 olmalı.")
        if type(self.min_refresh_cooldown) is not int or self.min_refresh_cooldown < 1:
            raise ValueError("min_refresh_cooldown en az 1 olmalı.")
        if not (0.0 < self.min_sam2_yolo_iou <= 1.0) or not (0.0 <= self.min_sam2_score <= 1.0):
            raise ValueError("SAM2 doğrulama eşikleri geçersiz.")
        if type(self.min_refined_area_px) is not int or self.min_refined_area_px < 1:
            raise ValueError("min_refined_area_px pozitif tam sayı olmalı.")


class HybridYoloSam2Tracker:
    """Experimental hybrid candidate: per-frame verified YOLO instance mask + controlled optional SAM2 refresh.

    Safety guarantees:
    - SAM2 runs ONLY synchronously on current frame `frame_id` when triggered (enroll, interval, or YOLO anomaly).
    - SAM2 is prompted from the CURRENT frame's verified YOLO mask (eliminates recursive SAM2 mask shrinkage).
    - Refined allow mask on refresh frames is strictly `sam2_mask_t & yolo_mask_t` (never expands beyond YOLO).
    - On non-refresh frames, NO previous SAM2 mask is reused to open raw pixels; only current-frame YOLO mask is used.
    - Any stale/delayed SAM2 mask (`sam_frame_id != frame_id`) is hard-rejected.
    - If SAM2 fails or disagrees with YOLO (`IoU < min_sam2_yolo_iou`), fails closed (`AMBIGUOUS`/`FAILED`).
    """

    backend_name = "experimental_yolo_primary_sam2_refresh"

    def __init__(
        self,
        sam2_tracker: PersonTracker | None,
        *,
        yolo_config: YoloInstanceTrackerConfig = YoloInstanceTrackerConfig(),
        refresh_config: HybridSam2RefreshConfig = HybridSam2RefreshConfig(),
        is_real_model: bool = True,
        primary: YoloInstancePersonTracker | None = None,
    ) -> None:
        self.primary = primary or YoloInstancePersonTracker(yolo_config, is_real_model=is_real_model)
        self._sam2 = sam2_tracker
        self.refresh_config = refresh_config
        self.is_real_model = bool(is_real_model)
        self._last_refresh_frame_id: int | None = None
        self._last_mask: np.ndarray | None = None
        self.refresh_count: int = 0
        self.refresh_frames: list[int] = []
        self.sam2_refresh_times_ms: list[float] = []
        self.stale_mask_rejections: int = 0
        self.last_refresh_reason: str | None = None
        self.last_diagnostic_reason: str | None = None
        self._last_attempt_frame_id: int | None = None

    @property
    def _primary(self) -> YoloInstancePersonTracker:
        return self.primary

    def close(self) -> None:
        close = getattr(self._sam2, "close", None)
        if close is not None:
            close()

    @property
    def face_enrolled(self) -> bool:
        return self.primary.face_enrolled

    @property
    def last_face_similarity(self) -> float | None:
        return self.primary.last_face_similarity

    @property
    def last_overlap(self) -> bool:
        return self.primary.last_overlap

    def reset(self) -> None:
        self._primary.reset()
        if self._sam2 is not None:
            try:
                self._sam2.reset()
            except Exception:
                pass
        self._last_refresh_frame_id = None
        self._last_attempt_frame_id = None
        self._last_mask = None
        self.refresh_count = 0
        self.refresh_frames = []
        self.sam2_refresh_times_ms = []
        self.last_refresh_reason = None
        self.last_diagnostic_reason = None

    def select_target(self, frame_id: int, image: Image, prompt: TrackerPrompt) -> TrackResult:
        return self._primary.select_target(frame_id, image, prompt)

    def track(self, frame_id: int, image: Image) -> TrackResult:
        return self._primary.track(frame_id, image)

    def _should_refresh(self, frame_id: int, *, is_enroll: bool) -> str | None:
        if self._sam2 is None:
            return None
        if is_enroll:
            return "enroll" if self.refresh_config.refresh_on_enroll else None
        since = (
            frame_id - self._last_attempt_frame_id
            if self._last_attempt_frame_id is not None
            else frame_id
        )
        if self.refresh_config.refresh_interval > 0 and since >= self.refresh_config.refresh_interval:
            return "periodic"
        if since >= self.refresh_config.min_refresh_cooldown:
            if self._primary.last_overlap:
                return "overlap_verified"
            if self._primary.last_matched_yolo_score < self.refresh_config.trigger_on_low_yolo_score:
                return "low_yolo_score"
            ar = self._primary.last_area_ratio
            lim = self.refresh_config.trigger_on_area_change_ratio
            if ar > lim or ar < (1.0 / lim):
                return "area_change_trigger"
        return None

    def _prompt_from_current_mask(
        self,
        mask: np.ndarray,
        size: tuple[int, int],
        *,
        yolo_result: YoloResult | None = None,
    ) -> TrackerPrompt | None:
        derived = _mask_to_prompt_box_and_point(mask)
        if derived is None:
            return None
        box_arr, point_arr, label_arr = derived
        x0, y0, x1, y1 = (int(v) for v in box_arr)
        box = (x0, y0, max(1, x1 - x0 + 1), max(1, y1 - y0 + 1))
        points: list[tuple[int, int]] = [(int(point_arr[0, 0]), int(point_arr[0, 1]))]
        labels: list[int] = [int(label_arr[0])]
        if yolo_result is not None:
            neg_added = 0
            for hit in yolo_result.hits:
                if hit.label != "person" or hit.mask is None or hit.mask.shape != mask.shape:
                    continue
                if _mask_iou(hit.mask, mask) >= 0.45:
                    continue
                exclusive = hit.mask & ~mask
                if int(np.count_nonzero(exclusive)) < 64:
                    continue
                neg_derived = _mask_to_prompt_box_and_point(exclusive)
                if neg_derived is None:
                    continue
                neg_pt = (int(neg_derived[1][0, 0]), int(neg_derived[1][0, 1]))
                if neg_pt not in points:
                    points.append(neg_pt)
                    labels.append(0)
                    neg_added += 1
                    if neg_added >= 3:
                        break
        prompt = TrackerPrompt(box=box, points=tuple(points), point_labels=tuple(labels))
        prompt.validate_for_size(size)
        return prompt

    def apply_external_refresh_mask(
        self,
        *,
        mask_frame_id: int | None,
        current_frame_id: int,
        external_mask: np.ndarray | None,
        current_yolo_mask: np.ndarray,
        size: tuple[int, int],
    ) -> tuple[bool, str | None, np.ndarray | None]:
        """Validate an externally produced SAM2 refresh mask; stale/delayed masks are ALWAYS rejected."""
        ok, reason, sealed_ext = validate_fresh_mask(mask_frame_id, current_frame_id, external_mask, size)
        if not ok or sealed_ext is None:
            if reason == "stale_mask_frame_mismatch":
                self.stale_mask_rejections += 1
            return False, reason, None
        iou = _mask_iou(sealed_ext, current_yolo_mask)
        if iou < self.refresh_config.min_sam2_yolo_iou:
            return False, "sam2_yolo_refresh_disagreement", None
        refined = sealed_ext & current_yolo_mask
        if int(np.count_nonzero(refined)) < self.refresh_config.min_refined_area_px:
            return False, "sam2_refined_mask_too_small", None
        return True, None, seal_mask(refined, size)

    def _run_controlled_sam2_refresh(
        self,
        frame_id: int,
        image: Image,
        primary_res: TrackResult,
        *,
        reason: str,
        started: float,
        yolo_result: YoloResult | None = None,
    ) -> TrackResult:
        assert self._sam2 is not None and primary_res.mask is not None
        self._last_attempt_frame_id = frame_id
        size = primary_res.size
        yolo_prompt = self._prompt_from_current_mask(primary_res.mask, size, yolo_result=yolo_result)
        if yolo_prompt is None:
            self.last_diagnostic_reason = "refresh_prompt_failed"
            return TrackResult(
                frame_id=frame_id,
                size=size,
                status=TrackStatus.LOST,
                elapsed_ms=(perf_counter() - started) * 1000.0,
                backend=self.backend_name,
                real_model=self.is_real_model,
            )

        sam_started = perf_counter()
        try:
            # Prompt synchronously from CURRENT verified YOLO mask (never an old shrinking SAM2 mask).
            self._sam2.reset()
            sam_res = self._sam2.select_target(frame_id, image, yolo_prompt)
        except Exception as exc:
            sam_ms = (perf_counter() - sam_started) * 1000.0
            self.sam2_refresh_times_ms.append(sam_ms)
            self.last_diagnostic_reason = "sam2_refresh_exception"
            return TrackResult(
                frame_id=frame_id,
                size=size,
                status=TrackStatus.FAILED,
                elapsed_ms=(perf_counter() - started) * 1000.0,
                backend=self.backend_name,
                real_model=self.is_real_model,
                error=f"{type(exc).__name__}: {exc}",
            )
        sam_ms = (perf_counter() - sam_started) * 1000.0
        self.sam2_refresh_times_ms.append(sam_ms)

        if isinstance(sam_res, TrackResult) and sam_res.frame_id != frame_id:
            self.stale_mask_rejections += 1
            self.last_diagnostic_reason = "stale_sam2_mask_rejected"
            return TrackResult(
                frame_id=frame_id,
                size=size,
                status=TrackStatus.FAILED,
                elapsed_ms=(perf_counter() - started) * 1000.0,
                backend=self.backend_name,
                real_model=self.is_real_model,
                error="stale_sam2_frame_mismatch",
            )

        sam_ok, sam_reason, sam_mask = validate_track_result(
            sam_res,
            expected_frame_id=frame_id,
            expected_size=size,
            min_score=self.refresh_config.min_sam2_score,
            min_area_px=self.refresh_config.min_refined_area_px,
        )
        if not sam_ok or sam_mask is None:
            self.last_diagnostic_reason = f"sam2_refresh_rejected:{sam_reason}"
            return TrackResult(
                frame_id=frame_id,
                size=size,
                status=TrackStatus.AMBIGUOUS if sam_reason in ("track_ambiguous", "track_low_confidence") else TrackStatus.LOST,
                score=float(sam_res.score) if isinstance(sam_res, TrackResult) and isfinite(sam_res.score) else 0.0,
                elapsed_ms=(perf_counter() - started) * 1000.0,
                backend=self.backend_name,
                real_model=self.is_real_model,
            )

        ref_ok, ref_reason, refined_mask = self.apply_external_refresh_mask(
            mask_frame_id=sam_res.frame_id,
            current_frame_id=frame_id,
            external_mask=sam_mask,
            current_yolo_mask=primary_res.mask,
            size=size,
        )
        if not ref_ok or refined_mask is None:
            self.last_diagnostic_reason = ref_reason
            return TrackResult(
                frame_id=frame_id,
                size=size,
                status=TrackStatus.AMBIGUOUS,
                score=min(float(primary_res.score), float(sam_res.score)),
                elapsed_ms=(perf_counter() - started) * 1000.0,
                backend=self.backend_name,
                real_model=self.is_real_model,
            )

        self._last_refresh_frame_id = frame_id
        self.refresh_count += 1
        self.refresh_frames.append(frame_id)
        self.last_refresh_reason = reason
        self.last_diagnostic_reason = f"ok_sam2_refresh:{reason}"
        self._last_mask = refined_mask
        return TrackResult(
            frame_id=frame_id,
            size=size,
            status=TrackStatus.TRACKED,
            mask=refined_mask,
            score=min(float(primary_res.score), float(sam_res.score)),
            elapsed_ms=(perf_counter() - started) * 1000.0,
            backend=self.backend_name,
            real_model=self.is_real_model,
        )

    def select_target_with_yolo(
        self,
        frame_id: int,
        image: Image,
        prompt: TrackerPrompt,
        yolo_result: YoloResult,
    ) -> TrackResult:
        started = perf_counter()
        self.reset()
        primary_res = self._primary.select_target_with_yolo(frame_id, image, prompt, yolo_result)
        if primary_res.status != TrackStatus.TRACKED or primary_res.mask is None:
            self.last_diagnostic_reason = self._primary.last_diagnostic_reason
            return TrackResult(
                frame_id=primary_res.frame_id,
                size=primary_res.size,
                status=primary_res.status,
                mask=None,
                score=primary_res.score,
                elapsed_ms=(perf_counter() - started) * 1000.0,
                backend=self.backend_name,
                real_model=self.is_real_model,
                error=primary_res.error,
            )

        reason = self._should_refresh(frame_id, is_enroll=True)
        if reason is not None:
            ref_res = self._run_controlled_sam2_refresh(
                frame_id, image, primary_res, reason=reason, started=started, yolo_result=yolo_result
            )
            if ref_res.status == TrackStatus.TRACKED:
                return ref_res
            if not self.refresh_config.optional_refinement:
                self._primary.reset()
                return ref_res

        self._last_mask = primary_res.mask
        self.last_diagnostic_reason = "ok_yolo_primary"
        return TrackResult(
            frame_id=primary_res.frame_id,
            size=primary_res.size,
            status=TrackStatus.TRACKED,
            mask=primary_res.mask,
            score=primary_res.score,
            elapsed_ms=(perf_counter() - started) * 1000.0,
            backend=self.backend_name,
            real_model=self.is_real_model,
        )

    def track_with_yolo(
        self,
        frame_id: int,
        image: Image,
        yolo_result: YoloResult,
    ) -> TrackResult:
        started = perf_counter()
        primary_res = self._primary.track_with_yolo(frame_id, image, yolo_result)
        if primary_res.status != TrackStatus.TRACKED or primary_res.mask is None:
            self.last_diagnostic_reason = self._primary.last_diagnostic_reason
            return TrackResult(
                frame_id=primary_res.frame_id,
                size=primary_res.size,
                status=primary_res.status,
                mask=None,
                score=primary_res.score,
                elapsed_ms=(perf_counter() - started) * 1000.0,
                backend=self.backend_name,
                real_model=self.is_real_model,
                error=primary_res.error,
            )

        reason = self._should_refresh(frame_id, is_enroll=False)
        if reason is not None:
            result = self._run_controlled_sam2_refresh(
                frame_id, image, primary_res, reason=reason, started=started, yolo_result=yolo_result
            )
            if result.status == TrackStatus.TRACKED or not self.refresh_config.optional_refinement:
                return result

        # Non-refresh frame: strictly use fresh current-frame YOLO mask (NEVER reuse previous SAM2 mask!).
        self._last_mask = primary_res.mask
        self.last_diagnostic_reason = "ok_yolo_primary"
        return TrackResult(
            frame_id=primary_res.frame_id,
            size=primary_res.size,
            status=TrackStatus.TRACKED,
            mask=primary_res.mask,
            score=primary_res.score,
            elapsed_ms=(perf_counter() - started) * 1000.0,
            backend=self.backend_name,
            real_model=self.is_real_model,
        )
