from dataclasses import dataclass, field, replace
from collections.abc import Callable
from copy import copy
from enum import StrEnum
import logging
from math import isfinite
from time import perf_counter

import cv2
import numpy as np

from change_detection import Rectangle
from config import SensitiveConfig
from coverage_checks import (
    _PARTIAL_IBAN_BASIS,
    _combine_visual_iban_hits,
    _field_already_masked,
    _flat_panel_boundary,
    _iban_table_fragments,
    _iban_viewport_edges,
    _inline_label_box,
    _interface_strokes,
    _is_background_outside,
    _merge_context_findings,
    _old_ink,
    _partial_iban_rows,
    _plain_gradient,
    _public_bank_labels,
    _recognized_replacement,
    _same_rechecked_iban,
    _visual_box_is_public_label,
    _visual_conflicts_with_ocr,
    _visual_email_on_empty_background,
    moved_label,
)
from masking import MaskPolicy, mask_frame, mask_regions, require_box, require_image
from ocr import Image, OcrText
from ocr_worker import Scan
from regional import (Plan, RegionalConfig, choose_regions, contains, covered, crosses_margin, motion_candidate,
                      motion_input, pixel_changes, pixel_changes_in_regions, region_view, scroll_preview, translate,
                      verified_motion_hint)
from sensitive import (INPUT_FIELD, VISUAL_MODEL, YOLO_MODEL, SensitiveFinding, SensitiveResult, SourceSpan,
                       analyze_sensitive, clip, cover, geometric_finding, intersection_area)
from sensitive_rules import Category, Status, valid_iban
from smart_fields import LABELS, field_interior, find_fields
from visual_pii import CLASSES, VisualResult, score_threshold
from visual_yolo import YOLO_CLASSES, YoloResult, track_scrolled_qr, yolo_score_threshold

_log = logging.getLogger(__name__)


class FrameState(StrEnum):
    WAITING = "bekliyor"
    ANALYZING = "analiz ediliyor"
    PROCESSED = "islendi"
    FAILED = "basarisiz"
    STALE = "eski veya gecersiz"


@dataclass(frozen=True)
class CaptureSource:
    monitor: str | int
    monitor_bounds: Rectangle
    region: Rectangle
    window: bool = False

    @property
    def size(self) -> tuple[int, int]:
        return self.region[2], self.region[3]


@dataclass(frozen=True)
class Pending:
    frame_id: int
    source: CaptureSource
    captured_at: float
    plan: Plan | None = None
    captured_done_at: float | None = None


@dataclass(frozen=True)
class PipelineTimes:
    capture_done: float | None
    change_done: float
    ocr_started: float | None
    ocr_done: float | None
    detection_done: float
    masking_done: float
    approved: float


@dataclass(frozen=True)
class SafeMetrics:
    mask_count: int
    detection_ms: float
    mask_ms: float
    production_ms: float
    total_ms: float
    update_ms: float | None
    ocr_ms: float = 0.0
    mode: str = "full"
    reason: str = "full"
    times: PipelineTimes | None = None
    finding_count: int = 0
    motion_ms: float = 0.0
    reused_pixels: int = 0
    ocr_pixels: int = 0
    visual_ms: float = 0.0
    field_ms: float = 0.0
    guarded_count: int = 0
    context_ocr_ms: float = 0.0
    visual_reused: bool = False
    plan_ms: float = 0.0
    yolo_ms: float = 0.0
    yolo_reused: bool = False


@dataclass(frozen=True)
class MaskDetail:
    bounds: Rectangle
    category: Category | str | None
    origin: str
    status: Status | None = None


@dataclass(frozen=True)
class SafeOutput:
    image: Image = field(repr=False, compare=False)
    state: FrameState
    frame_id: int | None = None
    pending_id: int | None = None
    metrics: SafeMetrics | None = None
    failure: str | None = None
    captured_at: float | None = None
    published_at: float | None = None
    masks: tuple[MaskDetail, ...] = ()


@dataclass(frozen=True)
class Approved:
    frame_id: int
    image: Image = field(repr=False, compare=False)
    metrics: SafeMetrics
    published_at: float
    captured_at: float
    raw: Image | None = field(repr=False, compare=False)
    protected: tuple[SensitiveFinding, ...] = field(repr=False)
    coverage_anchors: tuple[tuple[SensitiveFinding, Image], ...] = field(default=(), repr=False, compare=False)
    masks: tuple[MaskDetail, ...] = ()
    has_transition_masks: bool = False


@dataclass(frozen=True)
class Cache:
    texts: tuple[OcrText, ...]
    full_at: float
    protected_blocks: frozenset[OcrText]


@dataclass(frozen=True)
class CoverageRetry:
    frame_id: int
    image: Image = field(repr=False)
    focus: Rectangle
    region: Rectangle
    ready_at: float
    exhausted: bool
    scene: bool = False


class UnverifiedCoverage(ValueError):
    def __init__(self, box: Rectangle, condition: str):
        self.box, self.condition = box, condition
        super().__init__(condition)


class SafeFrameManager:
    """Owns the publishable image. The capture loop owns submissions and calls it serially."""

    def __init__(self, source: CaptureSource, policy: MaskPolicy = MaskPolicy(), *, ocr_scale: float = 1,
                 regional: RegionalConfig | None = None, visual: bool = False, smart_fields: bool = False,
                 yolo: bool = False, diagnostic: Callable | None = None, allow_unverified_guards: bool = True):
        self.policy = policy
        self.ocr_scale = ocr_scale
        self.regional = regional
        self.visual = visual
        self.smart_fields = smart_fields
        self.yolo = yolo
        self.diagnostic = diagnostic
        self._allow_unverified_guards = allow_unverified_guards
        self.manual_masks: tuple[Rectangle, ...] = ()
        self.proactive_masks: tuple[Rectangle, ...] = ()
        self._proactive_overlay: tuple[int, tuple[Rectangle, ...], Image, float] | None = None
        self.source: CaptureSource | None = source
        self._size = source.size
        self.state = FrameState.WAITING
        self._pending: Pending | None = None
        self._last_id: int | None = None
        self._approved: Approved | None = None
        self._last_clear_scene: tuple[Approved, Cache] | None = None
        self._last_unguarded: tuple[Image, tuple[SensitiveFinding, ...]] | None = None
        self._show_approved = True
        self._black: Image | None = None
        self._failure: str | None = None
        self._cache: Cache | None = None
        self._force_full = False
        self._coverage_retries: list[CoverageRetry] = []
        self._last_shift: tuple[int, int] | None = None
        self._last_guard_recheck = float("-inf")

    def change_source(self, source: CaptureSource | None) -> None:
        if source == self.source:
            return
        self.source = source
        self.manual_masks = ()
        self.proactive_masks = ()
        self._proactive_overlay = None
        if source is not None:
            self._size = source.size
        self._pending = self._approved = self._black = None
        self._last_unguarded = None
        self._last_clear_scene = None
        self._show_approved = True
        self._cache = None
        self._force_full = False
        self._coverage_retries.clear()
        self._last_shift = None
        self._last_guard_recheck = float("-inf")
        self._failure = None
        self.state = FrameState.STALE

    @property
    def approved(self) -> Approved | None:
        return self._approved

    @property
    def retry_pending(self) -> bool:
        return bool(self._coverage_retries)

    def invalidate_cache(self) -> None:
        self._last_unguarded = None
        self._cache = None
        self._last_clear_scene = None
        self._force_full = True
        self._coverage_retries.clear()

    def restart(self, approved: Approved | None, *, visible: bool = True) -> None:
        self._last_unguarded = None
        self._approved = approved
        self._show_approved = visible
        self._pending = None
        self._failure = None
        self.state = FrameState.WAITING
        self._cache = None
        self._last_clear_scene = None
        self._force_full = approved is not None
        self._coverage_retries.clear()
        self._last_shift = None
        self._last_guard_recheck = float("-inf")

    def periodic_scan_due(self, now: float) -> bool:
        return (self._transition_scan_due(now)
                or (self.regional is not None and self.regional.enabled and self._cache is not None
                    and now - self._cache.full_at >= self.regional.full_interval))

    def _transition_scan_due(self, now: float) -> bool:
        return (self._approved is not None and self._approved.has_transition_masks
                and now - self._approved.published_at >= 0.25)

    def plan(self, image: Image, now: float | None = None, *,
             shift_hint: tuple[int, int] | None = None,
             dirty_rects: tuple[Rectangle, ...] | None = None) -> Plan:
        plan_started = perf_counter()
        now = plan_started if now is None else now
        retry = next((item for item in self._coverage_retries if np.array_equal(image, item.image)), None)
        if retry is None:
            retry = next((item for item in self._coverage_retries if not item.exhausted
                          and np.array_equal(region_view(image, item.focus),
                                             region_view(item.image, item.focus))), None)
        if retry is not None:
            if retry.exhausted and now < retry.ready_at:
                decision = Plan((), "coverage_retry_exhausted")
            elif now < retry.ready_at:
                decision = Plan((), "coverage_retry_wait")
            else:
                reason = "coverage_scene_retry" if retry.scene else "coverage_context_retry"
                evidence = self._scene_regions() if retry.scene else (retry.region,)
                decision = Plan(None, reason, evidence=evidence, retry_frame=retry.frame_id)
        elif self._transition_scan_due(now):
            decision = Plan(None, "periodic")
        elif self.regional is None or not self.regional.enabled:
            decision = Plan(None, "full_only")
        elif self._force_full:
            decision = Plan(None, "recovery")
        elif self._cache is None or self._approved is None or self._approved.raw is None:
            decision = Plan(None, "initial")
        elif self.periodic_scan_due(now):
            decision = Plan(None, "periodic")
        else:
            try:
                require_image(image, self._size)
                changes = (pixel_changes_in_regions(self._approved.raw, image, dirty_rects)
                           if dirty_rects and shift_hint is None else pixel_changes(self._approved.raw, image))
                changed = (bool(cv2.countNonZero(changes))
                           if self._approved.coverage_anchors or self.regional.motion else False)
                if self._approved.coverage_anchors and changed:
                    decision = choose_regions(changes, self._cache.texts, self.regional)
                    if decision.regions and not self._regions_clear_of_guards(decision.regions):
                        # A regional redraw must not overwrite any part of a carried mask.
                        decision = Plan(None, "guarded_area_recheck")
                else:
                    decision = (self._plan_motion(image, changes, shift_hint=shift_hint)
                                if self.regional.motion and changed
                                else choose_regions(changes, self._cache.texts, self.regional))
            except Exception:
                _log.debug("Bölgesel planlama başarısız; tam taramaya düşülüyor.", exc_info=True)
                decision = Plan(None, "coverage")
        if ((decision.regions is None or retry is not None)
                and self._approved is not None and self._approved.protected and self._last_clear_scene is not None):
            # A known clear view is a separate OCR baseline, regardless of the
            # old value type or the proportion of pixels that changed.
            scene_return = self._clear_scene_plan(image, now)
            if scene_return is not None:
                compared_at = perf_counter()
                return replace(scene_return, compared_at=compared_at, plan_ms=(compared_at - plan_started) * 1000)
        if decision.regions is None and not decision.evidence and self._is_iban_scene_change(image):
            # A rejected regional scan can leave the planner in full recovery.
            # In that state the first full scan still needs the scene check.
            try:
                recent_texts = self._cache.texts if self._cache else ()
                if motion_candidate(self._approved.raw, image, recent_texts) is None:
                    decision = replace(decision, reason="coverage_scene_check", evidence=self._scene_regions())
            except (ValueError, cv2.error):
                pass
        if (retry is None and not decision.evidence and (decision.regions is None or decision.reason == "unchanged")
                and self._approved is not None and self._approved.coverage_anchors
                and (decision.reason != "unchanged" or self._approved.metrics.reason != "iban_guard_recheck")
                and now - self._last_guard_recheck >= 1.8
                and all(hit.category == Category.IBAN for hit in self._approved.protected)):
            decision = Plan(None, "iban_guard_recheck", evidence=self._scene_regions())
        compared_at = perf_counter()
        return replace(decision, compared_at=compared_at, base_id=self._approved.frame_id if self._approved else None,
                       plan_ms=(compared_at - plan_started) * 1000)

    def _clear_scene_plan(self, image: Image, now: float) -> Plan | None:
        if self._last_clear_scene is None or self.regional is None or not self.regional.enabled:
            return None
        clear, cache = self._last_clear_scene
        if now - cache.full_at >= self.regional.full_interval:
            return None
        changes = pixel_changes(clear.image, image)
        if any(cv2.countNonZero(region_view(changes, span.bounds))
               for hit in self._approved.protected for span in hit.sources):
            return None
        if not cv2.countNonZero(changes):
            # Use a small normal OCR pass without special-casing the publish gate.
            changes[0, 0] = 255
        plan = choose_regions(changes, cache.texts, self.regional)
        if not plan.regions:
            return None
        return replace(plan, reason="clear_scene_return", base_id=clear.frame_id)

    def _regions_clear_of_guards(self, regions: tuple[Rectangle, ...]) -> bool:
        previous = self._approved
        return previous is None or not any(
            intersection_area(region, box)
            for hit, _ in previous.coverage_anchors
            for box in mask_regions(hit, self._size, self.policy)
            for region in regions
        )

    def _coverage_diagnostic(self, scan: Scan, plan: Plan | None, protected, condition, **details):
        if self.diagnostic is None:
            return
        prior = self._approved
        focus = details.get("focus")
        if prior is not None and prior.raw is not None and focus is not None:
            old = region_view(prior.raw, focus)
            current = region_view(scan.image, focus)
            if old.shape == current.shape and old.size:
                old_ink, current_ink = _old_ink(old), _old_ink(current)
                details["focus_pixels"] = {
                    "changed": int(np.count_nonzero(np.any(old != current, axis=2))),
                    "old_ink": int(np.count_nonzero(old_ink)) if old_ink is not None else None,
                    "current_ink": int(np.count_nonzero(current_ink)) if current_ink is not None else None,
                    "identical_old_ink": (int(np.count_nonzero(old_ink & np.all(old == current, axis=2)))
                                          if old_ink is not None else None),
                }
        self.diagnostic("coverage", frame_id=scan.frame_id, approved_id=prior.frame_id if prior else None,
                        approved_age_ms=round((perf_counter()-prior.captured_at)*1000) if prior else None,
                        old_masks=[box for hit in prior.protected for box in mask_regions(hit, self._size, self.policy)] if prior else [],
                        new_masks=[box for hit in protected for box in mask_regions(hit, self._size, self.policy)],
                        ocr_boxes=[block.bounds for block in scan.result.texts],
                        context_boxes=[block.bounds for block in scan.evidence_texts],
                        mode="regional" if scan.regional else "full", regions=plan.regions if plan else None,
                        condition=condition, shift=plan.shift if plan else None, **details)

    def _plan_motion(self, image: Image, unaligned: Image, *,
                     shift_hint: tuple[int, int] | None = None) -> Plan:
        assert self._approved is not None and self._approved.raw is not None and self._cache and self.regional
        started = perf_counter()
        before, texts = self._approved.raw, self._cache.texts
        motion_plan = None
        try:
            shift = None
            for candidate in (shift_hint, self._last_shift):
                if candidate is not None and verified_motion_hint(before, image, texts, candidate):
                    shift = candidate
                    break
            if shift is None:
                shift = motion_candidate(before, image, texts)
            if shift is not None and self._moved_sources(image, shift) is not None:
                changes, translated = motion_input(before, image, texts, shift)
                plan = choose_regions(changes, translated, self.regional)
                if plan.regions:
                    motion_plan = replace(plan, reason="motion", shift=shift)
        except Exception:
            _log.debug("Hareket planı hesaplanamadı.", exc_info=True)
        elapsed = (perf_counter() - started) * 1000
        if motion_plan is not None:
            area = sum(w*h for _, _, w, h in motion_plan.regions)
            if area < cv2.countNonZero(unaligned):
                return replace(motion_plan, motion_ms=elapsed)
        regular = choose_regions(unaligned, texts, self.regional)
        if motion_plan is not None and (regular.regions is None or area < sum(w*h for _, _, w, h in regular.regions)):
            regular = motion_plan
        return replace(regular, motion_ms=elapsed)

    def _protection_enabled(self, hit: SensitiveFinding) -> bool:
        if not self.policy.accepts(hit):
            return False
        if hit.basis == YOLO_MODEL and not self.yolo:
            return False
        if hit.basis == VISUAL_MODEL and not self.visual:
            return False
        if hit.basis == INPUT_FIELD and not self.smart_fields:
            return False
        return True

    def _moved_sources(self, image: Image, shift: tuple[int, int]):
        previous = self._approved
        assert previous is not None and previous.raw is not None
        moved = []
        for hit in previous.protected:
            if not self._protection_enabled(hit):
                continue
            for span in (*hit.sources, *hit.label_sources):
                source = span.bounds
                target = translate(source, shift)
                if clip(target, self._size) != target or not np.array_equal(region_view(previous.raw, source),
                                                                             region_view(image, target)):
                    return None
            moved.append((hit, tuple(translate(span.bounds, shift) for span in hit.sources)))
        return moved

    def queue(self, frame_id: int, captured_at: float, *, plan: Plan | None = None,
              captured_done_at: float | None = None) -> bool:
        if self._pending is not None or self.source is None or (self._last_id is not None and frame_id <= self._last_id):
            return False
        if plan and (plan.regions == () or (plan.regions is not None and
                                           (not self.regional or not self.regional.enabled or
                                            (self._force_full and plan.reason != "clear_scene_return")))):
            return False
        self._pending = Pending(frame_id, self.source, captured_at, plan, captured_done_at)
        self._last_id = frame_id
        self.state = FrameState.WAITING
        self._failure = None
        return True

    def begin(self, frame_id: int) -> bool:
        if self.state != FrameState.WAITING or self._pending is None or self._pending.frame_id != frame_id:
            return False
        self.state = FrameState.ANALYZING
        if self._pending.plan is not None and self._pending.plan.reason in (
                "iban_guard_recheck", "coverage_scene_check", "coverage_scene_retry"):
            self._last_guard_recheck = perf_counter()
        if self._pending.plan is not None and self._pending.plan.retry_frame is not None:
            for index, retry in enumerate(self._coverage_retries):
                if retry.frame_id == self._pending.plan.retry_frame:
                    self._coverage_retries[index] = replace(retry, exhausted=True, ready_at=perf_counter() + .25)
                    break
        return True

    def fail(self, step: str, *, reset_cache: bool = False) -> None:
        if reset_cache:
            self.invalidate_cache()
        if reset_cache or (self._pending and self._pending.plan and self._pending.plan.regions is not None):
            self._force_full = True
        if self._pending and self._pending.plan and self._pending.plan.reason == "clear_scene_return":
            self._last_clear_scene = None
        self._pending = None
        self.state = FrameState.FAILED
        self._failure = step

    def _reject(self) -> None:
        if self._pending and self._pending.plan and self._pending.plan.regions is not None:
            self._force_full = True
            if self._pending.plan.reason == "clear_scene_return":
                self._last_clear_scene = None
        self._pending = None
        self.state = FrameState.STALE
        self._failure = None

    def _regional_input(self, scan: Scan, plan: Plan) -> tuple[Image, tuple[OcrText, ...]]:
        regions = plan.regions
        cache, previous = self._cache, self._approved
        if plan.reason == "clear_scene_return":
            if self._last_clear_scene is None or plan.shift is not None:
                raise ValueError("Temiz görünüm önbelleği eşleşmedi.")
            previous, cache = self._last_clear_scene
        if not regions or cache is None or previous is None or previous.raw is None or plan.base_id != previous.frame_id:
            raise ValueError("Bölgesel önbellek eşleşmedi.")
        if scan.result.regions != regions or any(require_box(box, self._size) != box for box in regions):
            raise ValueError("OCR kapsamı eşleşmedi.")
        if previous.coverage_anchors and (plan.shift is not None or not self._regions_clear_of_guards(regions)):
            raise ValueError("Bölgesel tarama korunan eski alanla kesişiyor.")
        cached = cache.texts
        changes = pixel_changes(previous.raw, scan.image) if plan.shift is None else None
        protected_blocks = cache.protected_blocks
        if plan.shift is not None:
            if not self.regional or not self.regional.motion or self._moved_sources(scan.image, plan.shift) is None:
                raise ValueError("Önceki hassas alanın taşınması doğrulanamadı.")
            changes, cached = motion_input(previous.raw, scan.image, cache.texts, plan.shift)
            shifted_protected = {translate(text.bounds, plan.shift) for text in cache.texts if text in protected_blocks}
            stationary_protected = {
                text.bounds for text in cache.texts
                if text in protected_blocks
                and np.array_equal(region_view(previous.raw, text.bounds), region_view(scan.image, text.bounds))
            }
            protected_blocks = frozenset(
                text for text in cached if text.bounds in shifted_protected or text.bounds in stationary_protected
            )
        if changes is None or not covered(changes, regions):
            raise ValueError("Taranmamış alan değişti.")

        current = scan.result.texts
        if plan.shift is None and any(
                any(intersection_area(region, box) for region in regions)
                and not any(contains(region, box) for region in regions)
                for hit in previous.protected if any(span.value_box is not None for span in hit.sources)
                for box in mask_regions(hit, self._size, self.policy)):
            raise ValueError("Önceki değer maskesi bölge sınırında kesildi.")
        for text in current:
            box = require_box(text.bounds, self._size)
            if box != text.bounds or not any(contains(region, box) and not crosses_margin(box, region, self._size)
                                             for region in regions):
                raise ValueError("OCR bloğu bölge sınırında veya dışında.")

        retained = []
        for text in cached:
            box = require_box(text.bounds, self._size)
            if not any(intersection_area(region, box) for region in regions):
                retained.append(text)
                continue
            if not any(contains(region, box) for region in regions):
                raise ValueError("Önbellekteki OCR bloğu kesildi.")
            overlaps = [item for item in current if intersection_area(box, item.bounds)]
            # A conflicting read of an unchanged value or label can remove an existing mask.
            words = text.text.split()
            consistent = overlaps and (text not in protected_blocks
                                       or any(item.text.split() == words for item in overlaps))
            source = translate(box, (-plan.shift[0], -plan.shift[1])) if plan.shift is not None else box
            unchanged_in_place = (plan.shift is not None
                                  and np.array_equal(region_view(previous.raw, box), region_view(scan.image, box)))
            unchanged_shifted = (clip(source, self._size) == source
                                 and np.array_equal(region_view(previous.raw, source), region_view(scan.image, box)))
            if not consistent and (unchanged_shifted or unchanged_in_place):
                raise ValueError("Değişmeyen OCR bloğu doğrulanamadı.")

        if plan.shift is not None:
            return scan.image.copy(), (*retained, *current)
        image = previous.image.copy()
        for region in regions:
            region_view(image, region)[:] = region_view(scan.image, region)
        return image, (*retained, *current)

    @staticmethod
    def _dynamic_detection(hit: SensitiveFinding) -> bool:
        return hit.basis == YOLO_MODEL and hit.category in ("yolo:face", "yolo:qr_code")

    def _screen_transition(self, scan, protected, plan, relocated_qrs: frozenset[int] = frozenset()):
        """Dynamic detections are already scanned on the full current frame; do not linger old masks."""
        return ()

    def _retained_protections(self, scan: Scan, protected: tuple[SensitiveFinding, ...],
                              plan: Plan | None = None, *, guarded: list | None = None,
                              retained_anchors: list | None = None) -> tuple[SensitiveFinding, ...]:
        previous = self._approved
        if previous is None or previous.raw is None or not previous.protected:
            return ()
        current_masks = [box for hit in protected for box in mask_regions(hit, self._size, self.policy)]
        # A standalone label linked to a currently masked value is public text.
        public_labels = [span.block.bounds for hit in protected for span in hit.label_sources
                         if not span.block.text[:span.start].strip() and not span.block.text[span.end:].strip(" \t:=")]
        reuse_area = None
        if plan is not None and plan.shift is not None:
            dx, dy = plan.shift
            w, h = self._size
            reuse_area = (max(dx, 0), max(dy, 0), w - abs(dx), h - abs(dy))
        retained = []
        anchors = {id(hit): image for hit, image in previous.coverage_anchors}
        for prior in previous.protected:
            if not self._protection_enabled(prior):
                continue
            boxes = tuple(require_box(span.bounds, self._size) for span in prior.sources)
            exposed = [box for box in boxes if not any(contains(mask, box) for mask in current_masks)]
            if not exposed:
                continue
            reference = anchors.get(id(prior), previous.raw)
            # On regional scans, a guard already approved on unchanged pixels can stay opaque.
            # On full scans, always compare carried guards against their original sensitive
            # reference so a cleared ghost guard never locks onto a static post-scroll scene.
            unchanged_reference = (
                previous.raw
                if (scan.regional and id(prior) in anchors and not self._dynamic_detection(prior))
                else reference
            )
            unchanged = all(np.array_equal(region_view(unchanged_reference, box), region_view(scan.image, box))
                            for box in boxes)
            if (plan is not None and plan.shift is not None and self._dynamic_detection(prior)
                    and all(any(contains(mask, translate(box, plan.shift)) for mask in current_masks)
                            for box in boxes)):
                # The motion path proved the translated pixels before this check.
                # Only a pixel-identical duplicate still needs the old mask.
                if not unchanged:
                    continue
            qr_occluded = False
            if (not unchanged and prior.basis == YOLO_MODEL and prior.category == "yolo:qr_code"
                    and not any(hit.category == prior.category and intersection_area(hit.source_bounds, prior.source_bounds)
                                for hit in protected)):
                # A cursor or a small overlay can interrupt QR detection while
                # leaving the code readable. Keep masking locally without a retry.
                old_qr = region_view(reference, prior.source_bounds)
                new_qr = region_view(scan.image, prior.source_bounds)
                changed = pixel_changes(old_qr, new_qr)
                qr_occluded = cv2.countNonZero(changed) <= changed.size * 0.10
            if unchanged or qr_occluded:
                inline_labels = tuple(span for span in prior.label_sources if span.block.bounds in boxes)
                carried = replace(prior, frame_id=scan.frame_id, label_sources=inline_labels)
                retained.append(carried)
                if retained_anchors is not None and (id(prior) in anchors or qr_occluded):
                    retained_anchors.append((carried, reference))
                continue
            # YOLO scans the entire image even on regional OCR jobs. A changed
            # face or QR is handled by the render-only transition, never by OCR retries.
            if self._dynamic_detection(prior) and scan.yolo is not None:
                continue
            for x, y, w, h in exposed:
                box = (x, y, w, h)
                # The regional coverage check has proved these incoming pixels were
                # already analyzed at their old coordinates. Shifted sensitive boxes
                # are verified against this frame's masks before reaching this guard.
                if (reuse_area is not None and contains(reuse_area, box)
                        and not any(intersection_area(box, region) for region in plan.regions)):
                    continue
                display = np.ones((h, w), dtype=bool)
                label = _inline_label_box(prior, scan, reference, box, plan)
                if label is not None:
                    a, b, u, v = label
                    display[b-y:b+v-y, a-x:a+u-x] = False
                for a, b, u, v in (*current_masks, *public_labels):
                    left, top = max(x, a), max(y, b)
                    right, bottom = min(x + w, a + u), min(y + h, b + v)
                    if left < right and top < bottom:
                        display[top-y:bottom-y, left-x:right-x] = False
                current = region_view(scan.image, box)
                if not scan.regional and prior.category == Category.IBAN and valid_iban(prior.value):
                    tail = self._verified_clear_tail(scan.image, box)
                    if tail:
                        display[-tail:] = False
                pixels = current[display]
                if not len(pixels) or np.all(pixels == pixels[0]):
                    continue
                if (not scan.regional and self._last_clear_scene is not None
                        and np.array_equal(pixels, region_view(self._last_clear_scene[0].image, box)[display])):
                    # Returning to an earlier view can bring back non-text graphics
                    # where an IBAN was. All pixels about to be exposed were visible
                    # in a fully analyzed frame of this capture session.
                    continue
                background = None
                if not scan.regional:
                    expanded = clip(box, self._size, 2)
                    if expanded != box:
                        surroundings = region_view(scan.image, expanded)
                        if _plain_gradient(surroundings):
                            continue
                        # Alternating table fills and horizontal separators can
                        # be non-monotonic without containing any printed digits.
                        if (prior.category == Category.IBAN and expanded[2] > w
                                and np.all(surroundings == surroundings[:, :1])):
                            continue
                    if prior.category == Category.IBAN:
                        # A neighbouring new mask can hide part of the old box.
                        # Check every remaining pixel against its own row colour.
                        row_widths = np.count_nonzero(display, axis=1)
                        row_colours = current[np.arange(h), np.argmax(display, axis=1)]
                        narrow = (row_widths > 0) & (row_widths < 12)
                        edges_match = not np.any(narrow)
                        if not edges_match and x >= 4 and x + w + 4 <= self._size[0]:
                            left = scan.image[y:y+h, x-4:x]
                            right = scan.image[y:y+h, x+w:x+w+4]
                            edges_match = (np.all(left[narrow] == row_colours[narrow, None])
                                           and np.all(right[narrow] == row_colours[narrow, None]))
                        if edges_match and not np.any(display & np.any(current != row_colours[:, None], axis=2)):
                            continue
                    strokes, dominant = _interface_strokes(scan.image, reference, box, display)
                    background = dominant
                    if strokes is not None and np.any(strokes & display):
                        display &= ~strokes
                        if not np.any(display & np.any(current != background, axis=2)):
                            continue
                old = region_view(reference, box)
                if prior.basis == INPUT_FIELD and box == prior.source_bounds:
                    interior = field_interior((0, 0, w, h))
                    if min(interior[2:]) > 1 and _plain_gradient(region_view(current, interior)):
                        changed = pixel_changes(old, current)
                        if covered(changed, (interior,)):
                            continue
                if not scan.regional and _recognized_replacement(prior, scan, box, display, old, current, background):
                    continue
                old_ink = _old_ink(old)
                same_pixels = display & np.all(old == current, axis=2)
                old_ink_count = int(np.count_nonzero(old_ink & display)) if old_ink is not None else 0
                same_old_ink = int(np.count_nonzero(same_pixels & old_ink)) if old_ink is not None else 0
                if old_ink is not None and same_old_ink == 0:
                    rows, cols = np.nonzero(display)
                    top, bottom, left, right = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
                    visible_box = (x + left, y + top, right - left, bottom - top)
                    if _flat_panel_boundary(scan.image, visible_box):
                        continue
                    if not scan.regional and scan.result.texts and not np.any(same_pixels):
                        visible = np.s_[top:bottom, left:right]
                        new_ink = _old_ink(current[visible])
                        if new_ink is not None and not np.any(display[visible] & new_ink & old_ink[visible]):
                            continue
                # On a full scan, accept genuine scene/content replacement (including ClearType/Mica
                # boxes where _old_ink is None, white-on-white or dark-on-dark tab switches where
                # unrelated glyphs collide on a few pixels) only when normalized cross-correlation
                # proves the old glyphs are neither still present, recoloured, nor shifted in place.
                if not scan.regional:
                    is_high_risk = prior.category in (
                        Category.IBAN, Category.CARD, "yolo:credit_card", "yolo:id_card")
                    corr_limit = 0.35 if is_high_risk else 0.45
                    rows, cols = np.nonzero(display)
                    top, bottom, left, right = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
                    visible_box = (x + left, y + top, right - left, bottom - top)
                    visible = np.s_[top:bottom, left:right]
                    vis_pixels = int(np.count_nonzero(display))
                    changed_mask = display & np.any(old != current, axis=2)
                    changed_px = int(np.count_nonzero(changed_mask))
                    old_vis_gray = cv2.cvtColor(old[visible], cv2.COLOR_BGR2GRAY)
                    old_hgrad = (
                        float(np.mean(np.abs(old_vis_gray[:, 1:].astype(np.int16) - old_vis_gray[:, :-1].astype(np.int16))))
                        if old_vis_gray.shape[1] >= 2 else 0.0
                    )
                    new_changed_std = (
                        float(cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)[changed_mask].std())
                        if changed_px >= 16 else 99.0
                    )
                    # Allow NCC verification whenever real screen content (non-noise) was replaced,
                    # so old masks disappear on the exact same frame as the content without lingering.
                    old_ink_ok = (
                        (old_ink is None and (prior.category != Category.IBAN or new_changed_std < 18.0 or old_hgrad < 30.0))
                        or (old_ink is not None and (old_ink_count == 0
                                                     or same_old_ink * 20 <= old_ink_count * 9))
                    )
                    enough_change = (
                        (old_ink_count > 0 and changed_px * 10 >= old_ink_count * 7)
                        or (vis_pixels > 0 and changed_px * 100 >= vis_pixels * (4 if is_high_risk else 6))
                    )
                    if old_ink_ok and enough_change:
                        # When a stationary overlay (e.g., floating corner icon) overlaps part of
                        # the box, evaluate NCC on the changed sub-box so the static icon cannot
                        # pin a ghost mask forever.
                        c_rows, c_cols = np.nonzero(changed_mask)
                        if old_ink is None and c_rows.size:
                            ct, cb = int(c_rows.min()), int(c_rows.max()) + 1
                            cl, cr = int(c_cols.min()), int(c_cols.max()) + 1
                            eval_box = (x + cl, y + ct, cr - cl, cb - ct)
                            eval_slice = np.s_[ct:cb, cl:cr]
                        else:
                            eval_box = visible_box
                            eval_slice = visible
                        old_gray = cv2.cvtColor(old[eval_slice], cv2.COLOR_BGR2GRAY)
                        if min(old_gray.shape) >= 4 and float(old_gray.std()) >= 2.0:
                            search_box = clip(eval_box, self._size, 3)
                            search_gray = cv2.cvtColor(region_view(scan.image, search_box), cv2.COLOR_BGR2GRAY)
                            if (search_gray.shape[0] >= old_gray.shape[0]
                                    and search_gray.shape[1] >= old_gray.shape[1]
                                    and float(search_gray.std()) >= 2.0):
                                scores = cv2.matchTemplate(search_gray, old_gray, cv2.TM_CCOEFF_NORMED)
                                max_corr = float(np.max(np.abs(scores)))
                            else:
                                max_corr = 0.0
                            if max_corr < corr_limit:
                                continue
                condition = ("no_background_model" if old_ink is None else
                             "visible_old_foreground" if same_old_ink > 0 else
                             "unverified_replacement")
                if guarded is None:
                    raise UnverifiedCoverage(box, condition)
                guarded.append((replace(prior, frame_id=scan.frame_id), reference))
                break
        return tuple(retained)

    def _verified_clear_tail(self, image: Image, box: Rectangle) -> int:
        if self._last_clear_scene is None:
            return 0
        clear = self._last_clear_scene[0].image
        current = region_view(image, box)
        changed_rows = np.flatnonzero(np.any(current != region_view(clear, box), axis=(1, 2)))
        return box[3] - 1 - int(changed_rows[-1]) if changed_rows.size else box[3]

    def _guard_render_bounds(self, image: Image, hit: SensitiveFinding) -> Rectangle | None:
        if hit.category != Category.IBAN or not valid_iban(hit.value) or len(hit.sources) != 1:
            return None
        if hit.sources[0].needs_location:
            return None
        (box,) = mask_regions(hit, self._size, self.policy)
        x, y, width, height = box
        tail = self._verified_clear_tail(image, box)
        return (x, y, width, height - tail) if 0 < tail < height else None

    def _stable_protections(self, scan: Scan, findings: SensitiveResult, plan: Plan | None) -> SensitiveResult:
        previous = self._approved
        if (previous is None or previous.raw is None or not previous.protected
                or (plan is not None and plan.shift is not None)):
            return findings
        guarded = {id(hit) for hit, _ in previous.coverage_anchors}
        stable = []
        for hit in findings.findings:
            replacement = None
            if self._dynamic_detection(hit):
                stable.append(hit)
                continue
            if self.policy.accepts(hit) and not any(span.needs_location for span in hit.sources):
                for prior in previous.protected:
                    if (id(prior) in guarded or prior.category != hit.category or prior.value != hit.value
                            or prior.basis != hit.basis or prior.text != hit.text
                            or len(prior.sources) != len(hit.sources) or not self.policy.accepts(prior)):
                        continue
                    pairs = tuple((old.bounds, new.bounds) for old, new in zip(prior.sources, hit.sources))
                    if any(intersection_area(old, new) < .5 * min(old[2] * old[3], new[2] * new[3])
                           for old, new in pairs):
                        continue
                    old_masks = mask_regions(prior, self._size, self.policy)
                    stable_pixels = True
                    for pair in pairs:
                        for x, y, w, h in pair:
                            changed = np.any(region_view(previous.raw, (x, y, w, h)) !=
                                             region_view(scan.image, (x, y, w, h)), axis=2)
                            for a, b, u, v in old_masks:
                                left, top = max(x, a), max(y, b)
                                right, bottom = min(x + w, a + u), min(y + h, b + v)
                                if left < right and top < bottom:
                                    changed[top-y:bottom-y, left-x:right-x] = False
                            if np.any(changed):
                                stable_pixels = False
                                break
                        if not stable_pixels:
                            break
                    if stable_pixels:
                        replacement = replace(prior, frame_id=scan.frame_id)
                        break
            stable.append(replacement or hit)
        return replace(findings, findings=tuple(stable))

    def _local_recovery(self, scan, plan, protected):
        previous = self._approved
        if scan.regional or previous is None or previous.raw is None:
            return None, ()
        guarded, carried_anchors = [], []
        try:
            retained = self._retained_protections(scan, protected, plan, guarded=guarded,
                                                  retained_anchors=carried_anchors)
        except (ValueError, cv2.error):
            return None, ()
        # Every changed pixel must be covered by a current mask or a mask we carry
        # into this output. A move that adds visible pixels outside those masks is unsafe.
        masks = tuple(box for hit in (*protected, *retained, *(hit for hit, _ in guarded))
                      for box in mask_regions(hit, self._size, self.policy))
        if guarded and plan is not None and plan.evidence:
            hidden = (*masks, *self.manual_masks)
            known_clear = self._last_clear_scene
            matches_previous = covered(pixel_changes(previous.raw, scan.image), hidden)
            matches_clear = (not matches_previous and known_clear is not None and scan.evidence_regions == plan.evidence
                             and covered(pixel_changes(known_clear[0].image, scan.image), hidden))
            if (not matches_previous and not matches_clear and known_clear is not None
                    and scan.evidence_regions == plan.evidence
                    and all(hit.category == Category.IBAN and valid_iban(hit.value) for hit, _ in guarded)):
                # Entire desktop rows can reappear below a shortened window. Require
                # an exact match to a clear frame before ignoring those changes.
                restored = np.all(scan.image == known_clear[0].image, axis=(1, 2))
                changes = pixel_changes(previous.raw, scan.image)
                changes[restored] = 0
                matches_clear = covered(changes, hidden)
            if matches_previous or matches_clear:
                return (*retained, *(hit for hit, _ in guarded)), (*carried_anchors, *guarded)
        redetected = guarded and all(prior.value and any(
            current.category == prior.category and current.value == prior.value
            and all(any(contains(mask, span.bounds) for mask in mask_regions(current, self._size, self.policy))
                    for span in current.sources)
            for current in protected) for prior, _ in guarded)
        # A complete OCR scan can publish a changed page when every uncertain
        # old value is independently found and masked at its current location.
        # Keep the old boxes too until their former pixels are proven clear.
        if redetected:
            if self._cache is not None and any(hit.category in (Category.IBAN, Category.CARD) for hit, _ in guarded):
                try:
                    shift = motion_candidate(previous.raw, scan.image, self._cache.texts)
                    if shift is None:
                        old_guards = {id(hit) for hit, _ in previous.coverage_anchors}
                        iban_rows = {hit.value: hit.sources[0].block for hit in previous.protected
                                     if id(hit) not in old_guards and hit.category == Category.IBAN
                                     and len(hit.sources) == 1 and valid_iban(hit.value)}
                        if len(iban_rows) >= 2:
                            # Long, stationary headings can hide the table's motion
                            # in the general sample. Use distinct verified rows.
                            shift = motion_candidate(previous.raw, scan.image, tuple(iban_rows.values()))
                except (ValueError, cv2.error):
                    shift = None
                if shift is not None:
                    published_masks = tuple(box for hit in (*protected, *retained)
                                            for box in mask_regions(hit, self._size, self.policy))
                    published_masks += self.manual_masks
                    prior_sources = tuple(span.bounds for hit in previous.protected for span in hit.sources)
                    prior_sources += self.manual_masks
                    reverse = (-shift[0], -shift[1])

                    def was_visible_and_unchanged(box):
                        incoming = translate(box, reverse)
                        if clip(incoming, self._size) != incoming:
                            return False
                        # Reuse exact incoming pixels that previously contained no protected value.
                        # Mask padding is not evidence of a value in the incoming region.
                        exposed = pixel_changes(region_view(previous.raw, incoming), region_view(scan.image, box))
                        x, y, w, h = box
                        for source in prior_sources:
                            left, top, width, height = translate(source, shift)
                            a, b = max(x, left), max(y, top)
                            c, d = min(x+w, left+width), min(y+h, top+height)
                            if a < c and b < d:
                                exposed[b-y:d-y, a-x:c-x] = 255
                        for left, top, width, height in published_masks:
                            a, b = max(x, left), max(y, top)
                            c, d = min(x + w, left + width), min(y + h, top + height)
                            if a < c and b < d:
                                exposed[b-y:d-y, a-x:c-x] = 0
                        return not cv2.countNonZero(exposed)

                    # A re-detected value stays masked at its current location. The former
                    # location may be shown only when its incoming pixels were already visible.
                    guarded = [(hit, reference) for hit, reference in guarded if hit.category not in (Category.IBAN, Category.CARD)
                               or not all(was_visible_and_unchanged(span.bounds) for span in hit.sources)]
            return (*retained, *(hit for hit, _ in guarded)), (*carried_anchors, *guarded)
        if self._iban_table_stays_in_place(protected, guarded, scan.result.texts):
            # Keep the full old spans opaque if a widget hides part of a row
            # and OCR now reads only its prefix. Other columns already went
            # through a complete scan.
            current_masks = tuple(box for hit in protected for box in mask_regions(hit, self._size, self.policy))
            unique = {}
            for hit, reference in (*carried_anchors, *guarded):
                boxes = mask_regions(hit, self._size, self.policy)
                if not all(any(contains(mask, box) for mask in current_masks) for box in boxes):
                    unique.setdefault((hit.value, boxes), (hit, reference))
            plain_ids = {id(hit) for hit, _ in carried_anchors}
            anchors = tuple(unique.values())
            return (*(hit for hit in retained if id(hit) not in plain_ids),
                    *(hit for hit, _ in anchors)), anchors
        if (guarded and plan is not None and plan.reason in ("coverage_scene_check", "coverage_scene_retry")
                and plan.evidence == self._scene_regions() == scan.evidence_regions
                and self._is_iban_scene_change(scan.image)):
            anchors = {id(hit): reference for hit, reference in previous.coverage_anchors}
            old_values = tuple((hit, anchors.get(id(hit), previous.raw)) for hit in previous.protected)
            carried = tuple(hit for hit in retained if not any(hit is guard for guard, _ in carried_anchors))
            fresh_masks = tuple(box for hit in (*protected, *carried)
                                for box in mask_regions(hit, self._size, self.policy))
            if self._old_iban_pixels_covered(scan.image, (*fresh_masks, *self.manual_masks), old_values):
                return carried, ()
        if guarded and plan is not None and plan.evidence and scan.evidence_regions == plan.evidence:
            proven_scroll = self._recover_iban_scroll(scan, protected)
            if proven_scroll is not None:
                return proven_scroll, ()
        if guarded and self._allow_unverified_guards:
            # Never freeze a completed full scan: keep uncertain prior boxes
            # opaquely masked on the new frame so live streaming stays fluid.
            return (*retained, *(hit for hit, _ in guarded)), (*carried_anchors, *guarded)
        return None, ()

    def _fallback_carry_previous_masks(self, scan: Scan, protected: tuple[SensitiveFinding, ...]):
        """Last-resort fail-closed carry-forward on a full scan so the live stream never freezes."""
        previous = self._approved
        if previous is None or not previous.protected:
            return (), ()
        current_masks = tuple(box for hit in protected for box in mask_regions(hit, self._size, self.policy))
        anchors = {id(hit): ref for hit, ref in previous.coverage_anchors}
        carried: list[SensitiveFinding] = []
        carried_anchors: list[tuple[SensitiveFinding, Image]] = []
        for prior in previous.protected:
            if not self._protection_enabled(prior):
                continue
            try:
                boxes = tuple(require_box(span.bounds, self._size) for span in prior.sources)
            except ValueError:
                clipped = clip(prior.source_bounds, self._size)
                if min(clipped[2:]) <= 0:
                    continue
                prior = geometric_finding(scan.frame_id, clipped, prior.category, prior.basis, prior.ocr_confidence)
                boxes = (clipped,)
            if all(any(contains(mask, box) for mask in current_masks) for box in boxes):
                continue
            ref = anchors.get(id(prior), previous.raw)
            hit = replace(prior, frame_id=scan.frame_id, label_sources=())
            carried.append(hit)
            if ref is not None:
                carried_anchors.append((hit, ref))
        return tuple(carried), tuple(carried_anchors)

    def _iban_table_stays_in_place(self, protected, guarded, texts) -> bool:
        previous = self._approved
        if (previous is None or not guarded
                or any(hit.category != Category.IBAN for hit, _ in guarded)):
            return False

        def same_cell(prior, bounds):
            a, b, w, h = prior.source_bounds
            x, y, u, v = bounds
            return (abs(a - x) <= 12 and abs(b - y) <= 12
                    and intersection_area(prior.source_bounds, bounds)
                    >= .55 * min(w * h, u * v))

        def observed_prefix(prior):
            if not valid_iban(prior.value):
                return False
            for text in texts:
                if text.confidence < .90 or not same_cell(prior, text.bounds):
                    continue
                value = "".join(text.text.upper().split())
                if not value.startswith("TR") or not 18 <= len(value) < 26:
                    continue
                differences = [(old, new) for old, new in zip(prior.value, value) if old != new]
                if not differences:
                    return True
                if len(value) >= 21 and len(differences) == 1:
                    old, new = differences[0]
                    if old.isdigit() and not new.isdigit():
                        return True
            return False

        current = tuple(hit for hit in protected if hit.category == Category.IBAN)
        current_full = tuple(hit for hit in current if valid_iban(hit.value))
        anchors = [prior for prior in previous.protected
                   if prior.category == Category.IBAN and valid_iban(prior.value)
                   and any(prior.value == hit.value and same_cell(prior, hit.source_bounds) for hit in current_full)]

        for prior, _ in guarded:
            x, _, _, _ = prior.source_bounds
            agreeing = {hit.value for hit in anchors if abs(hit.source_bounds[0] - x) <= 16
                        and hit.value != prior.value}
            if len(agreeing) < 2:
                return False
            if not any(same_cell(prior, hit.source_bounds) and (
                    (hit.value == prior.value and valid_iban(hit.value))
                    or (hit.basis == _PARTIAL_IBAN_BASIS and valid_iban(prior.value)
                        and 18 <= len(hit.value) < 26 and prior.value.startswith(hit.value)))
                       for hit in current) and not observed_prefix(prior):
                return False
        return True

    def _recover_iban_scroll(self, scan, protected):
        """Transfer clipped sources on a proven scroll, and recheck old occurrences."""
        previous = self._approved
        assert previous is not None and previous.raw is not None
        priors = tuple(hit for hit in previous.protected if self._protection_enabled(hit))
        if not priors or not protected or any(hit.category != Category.IBAN for hit in (*priors, *protected)):
            return None
        refs = {id(hit): ref for hit, ref in previous.coverage_anchors}
        anchors = {hit.value: hit.sources[0].block for hit in priors
                   if valid_iban(hit.value) and id(hit) not in refs}
        if len(anchors) < 2:
            return None
        shift = motion_candidate(previous.raw, scan.image, tuple(anchors.values()),
                                 vertical_limit=self._size[1] * 2 // 3)
        if shift is None and self._cache is not None:
            shift = motion_candidate(previous.raw, scan.image, self._cache.texts,
                                     vertical_limit=self._size[1] * 2 // 3)
        if shift is None:
            return None
        masks = [box for hit in protected for box in mask_regions(hit, self._size, self.policy)]
        masks.extend(self.manual_masks)
        masks.extend(self.proactive_masks)
        inverse = (0, -shift[1])
        transported = []
        for prior in priors:
            if id(prior) in refs:
                continue  # Older guarded geometry was never certified in previous.raw.
            carried = []
            for span in prior.sources:
                visible = clip(translate(span.bounds, shift), self._size)
                if visible is None or any(contains(mask, visible) for mask in masks):
                    continue
                old = translate(visible, inverse)
                incoming = region_view(scan.image, visible)
                moved = np.all(region_view(previous.raw, old) == incoming, axis=(1, 2))
                if not moved.all():
                    # A browser viewport can end inside the capture. Exclude
                    # only rows already shown verbatim in the fixed UI.
                    fixed = np.all(region_view(previous.image, visible) == incoming, axis=(1, 2))
                    # A clipped last line can gain new rows below the
                    # previously visible glyphs. Mask those rows as well.
                    if not np.all(moved | fixed):
                        matching = region_view(previous.raw, old)[moved]
                        if len(matching) < 8 or float(matching.std()) < 2:
                            return None
                    rows = np.flatnonzero(moved | ~fixed)
                    if not rows.size:
                        continue
                    x, y, width, _ = visible
                    visible = (x, y + int(rows[0]), width, int(rows[-1] - rows[0]) + 1)
                carried.append(replace(span, value_box=visible))
                masks.append(visible)
            if carried:
                bounds = cover(tuple(span.bounds for span in carried))
                transported.append(replace(prior, frame_id=scan.frame_id, bounds=bounds,
                                           source_bounds=bounds, sources=tuple(carried), label_sources=()))
        # Exact translation certifies the moved pixels. Independently check for
        # another occurrence at the source position or anywhere else in the frame.
        old_values = tuple((hit, refs.get(id(hit), previous.raw)) for hit in priors)
        margins = []
        if not self._old_iban_pixels_covered(scan.image, tuple(masks), old_values, scroll_margins=margins):
            return None
        for hit, span, box in margins:
            transported.append(replace(hit, frame_id=scan.frame_id, bounds=box, source_bounds=box,
                                       sources=(replace(span, value_box=box),), label_sources=()))
        return tuple(transported)

    def _recheck_iban_guards(self, scan, plan, protected, retained, anchors):
        if (not anchors or scan.regional or plan is None
                or plan.reason not in ("iban_guard_recheck", "coverage_scene_check", "coverage_scene_retry")
                or not plan.evidence or plan.evidence != scan.evidence_regions
                or plan.evidence != self._scene_regions()):
            return retained, anchors, {}
        guard_ids = {id(hit) for hit, _ in anchors}
        verified = tuple(hit for hit in protected if hit.category == Category.IBAN
                         and len(hit.sources) == 1 and (valid_iban(hit.value) or hit.basis == _PARTIAL_IBAN_BASIS))
        fresh_masks = (*self.manual_masks, *(box for hit in (*protected, *retained) if id(hit) not in guard_ids
                                             for box in mask_regions(hit, self._size, self.policy)))
        cleared = set()
        extensions = {}
        matches_by_patch = {}
        for hit, reference in anchors:
            if hit.category != Category.IBAN or not (valid_iban(hit.value) or hit.basis == _PARTIAL_IBAN_BASIS):
                continue
            candidates = tuple(item for item in verified if _same_rechecked_iban(hit, item))
            if not candidates:
                continue
            trial = extensions.copy()
            if self._old_iban_pixels_covered(scan.image, fresh_masks, ((hit, reference),),
                                             candidates=candidates, extensions=trial, matches_by_patch=matches_by_patch):
                cleared.add(id(hit))
                extensions = trial
        replacements = {}
        for hit in verified:
            bounds = extensions.get(id(hit))
            if bounds is not None:
                span, = hit.sources
                replacements[id(hit)] = replace(hit, bounds=bounds, source_bounds=bounds,
                                               sources=(replace(span, value_box=bounds),))
        return (tuple(hit for hit in retained if id(hit) not in cleared),
                tuple((hit, ref) for hit, ref in anchors if id(hit) not in cleared), replacements)

    def _is_iban_scene_change(self, image):
        previous = self._approved
        return (previous is not None and previous.raw is not None and bool(previous.protected)
                and image.shape == previous.raw.shape and image.dtype == previous.raw.dtype
                and all(hit.category == Category.IBAN for hit in previous.protected)
                and cv2.countNonZero(pixel_changes(previous.raw, image)) >= image.shape[0] * image.shape[1] / 3)

    def _scene_regions(self):
        # The primary pass reads the entire frame. Read the old column again
        # with a tighter context so its text is presented at a different scale.
        boxes = tuple(span.bounds for hit in self._approved.protected for span in hit.sources)
        region = clip(cover(boxes), self._size, 40)
        return (region,)

    def _old_iban_pixels_covered(self, image, masks, old_values, *, candidates=(), extensions=None,
                                 matches_by_patch=None, scroll_margins=None):
        # An independent optical check rejects relocation of old IBAN pixels
        # when the OCR passes missed the value at its new position.
        current = None
        if matches_by_patch is None:
            matches_by_patch = {}
        candidate_boxes = tuple((candidate, mask_regions(candidate, self._size, self.policy)[0])
                                for candidate in candidates)
        for hit, reference in old_values:
            for span in hit.sources:
                template = cv2.cvtColor(region_view(reference, span.bounds), cv2.COLOR_BGR2GRAY)
                width, height = span.bounds[2:]
                if min(width, height) < 8 or float(template.std()) < 2:
                    return False
                # Search overlapping fragments as well as the whole value so
                # a cropped old IBAN cannot pass just because it lost one end.
                split = width * 3 // 5
                patches = (template, template[:, :split], template[:, -split:])
                if candidates and height >= 14:
                    rows = height * 3 // 5
                    patches += (template[:rows], template[-rows:])
                matched_value = False
                for index, patch in enumerate(patches):
                    if float(patch.std()) < 2:
                        continue
                    key = patch.shape, patch.tobytes()
                    matches = matches_by_patch.get(key)
                    if matches is None:
                        if current is None:
                            current = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                        scores = cv2.matchTemplate(current, patch, cv2.TM_CCOEFF_NORMED)
                        matches = np.argwhere(np.abs(scores) >= .92)[:65].copy()
                        matches_by_patch[key] = matches
                    if len(matches) > 64:
                        return False
                    for y, x in matches:
                        match = (int(x), int(y), patch.shape[1], patch.shape[0])
                        nearby = [(candidate, box) for candidate, box in candidate_boxes
                                  if contains(clip(box, self._size, 8), match)
                                  and intersection_area(box, match) * 5 >= match[2] * match[3] * 4]
                        if index == 0 and len(nearby) == 1:
                            matched_value = True
                        if any(contains(mask, match) for mask in masks):
                            continue
                        if scroll_margins is not None and any(
                                contains(clip(mask, self._size, 5), match)
                                and intersection_area(mask, match) * 5 >= match[2] * match[3] * 4
                                for mask in masks):
                            scroll_margins.append((hit, span, match))
                            continue
                        if len(nearby) != 1:
                            return False
                        candidate, box = nearby[0]
                        key = id(candidate)
                        extensions[key] = cover((extensions.get(key, box), match))
                if candidates and not matched_value:
                    return False
        return True

    def _known_protected_view(self, scan: Scan, protected) -> tuple[SensitiveFinding, ...] | None:
        previous = self._approved
        known = self._last_unguarded
        if (scan.regional or previous is None or not previous.coverage_anchors or known is None
                or not np.array_equal(known[0], scan.image)):
            return None
        # A pixel-identical view can inherit its own approved protections.
        # Include anything the current scan missed, alongside new detections.
        masks = tuple(box for hit in protected for box in mask_regions(hit, self._size, self.policy))
        return tuple(replace(hit, frame_id=scan.frame_id) for hit in known[1]
                     if self._protection_enabled(hit)
                     and not all(any(contains(mask, box) for mask in masks)
                                 for box in mask_regions(hit, self._size, self.policy)))

    def _full_scan_proves_old_areas(self, scan: Scan, protected: tuple[SensitiveFinding, ...]):
        """Use exact alignment to resolve a hold after a complete OCR scan."""
        previous, cache = self._approved, self._cache
        if scan.regional or previous is None or previous.raw is None or cache is None or previous.coverage_anchors:
            return None, "not_available"
        try:
            shift = motion_candidate(previous.raw, scan.image, cache.texts)
            moved = self._moved_sources(scan.image, shift) if shift is not None else None
            if not moved:
                return None, "no_alignment" if shift is None else "old_sources_mismatch"
            masks = tuple(box for hit in protected for box in mask_regions(hit, self._size, self.policy))
            retained = []
            for prior, boxes in moved:
                if not self._protection_enabled(prior) or all(any(contains(mask, box) for mask in masks) for box in boxes):
                    continue
                bounds = translate(prior.source_bounds, shift)
                if prior.basis in (VISUAL_MODEL, YOLO_MODEL, INPUT_FIELD):
                    retained.append(geometric_finding(scan.frame_id, bounds, prior.category, prior.basis,
                                                      prior.ocr_confidence, moved_label(prior, shift)))
                elif prior.value and len(boxes) == 1 and any(
                        hit.category == prior.category and hit.value == prior.value
                        and intersection_area(hit.source_bounds, bounds) >= .85 * bounds[2] * bounds[3]
                        for hit in protected):
                    # Exact shifted pixels and the same recognized sensitive value validate
                    # the small edge that the current OCR box may have missed after scrolling.
                    geometry = geometric_finding(scan.frame_id, bounds, prior.category, prior.basis,
                                                 prior.ocr_confidence)
                    span, = geometry.sources
                    retained.append(replace(geometry, status=prior.status, text=prior.text, value=prior.value,
                                            sources=(replace(span, value_box=bounds),)))
            retained = tuple(retained)
            masks += tuple(box for hit in retained if self.policy.accepts(hit) for box in mask_regions(hit, self._size, self.policy))
            if not all(any(contains(mask, box) for mask in masks) for _, boxes in moved for box in boxes):
                return None, "shifted_masks_incomplete"
            changes, _ = motion_input(previous.raw, scan.image, cache.texts, shift)
            for box in masks:
                region_view(changes, box)[:] = 0
            if all(not cv2.countNonZero(region_view(changes, span.bounds))
                   for prior, _ in moved for span in prior.sources):
                return retained, "verified"
            return None, "uncovered_alignment_changes"
        except (ValueError, cv2.error):
            return None, "alignment_failed"

    def complete(self, scan: Scan) -> bool:
        started = perf_counter()
        pending = self._pending
        plan = pending.plan if pending else None
        regions = plan.regions if plan else None
        clear_scene_return = regions is not None and plan.reason == "clear_scene_return"
        if (pending is None or self.state != FrameState.ANALYZING
                or pending.frame_id != scan.frame_id or pending.source != self.source
                or scan.regional != (regions is not None)):
            self._reject()
            return False
        if scan.result.error is not None:
            self.fail("OCR")
            return False

        size = pending.source.size
        expected_regions = regions or ((0, 0, *size),)
        expected_inputs = tuple((max(1, round(w * self.ocr_scale)), max(1, round(h * self.ocr_scale)))
                                for _, _, w, h in expected_regions)
        if (scan.result.input_sizes != expected_inputs
                or (scan.result.regions is not None and scan.result.regions != expected_regions)):
            self._reject()
            return False
        try:
            require_image(scan.image, size)
        except Exception:
            _log.debug("Kare boyutu/biçimi doğrulanamadı (frame=%s)", scan.frame_id, exc_info=True)
            self._reject()
            return False

        visual = scan.visual
        visual_hits = ()
        if self.visual:
            try:
                if (not isinstance(visual, VisualResult) or visual.error or visual.frame_id != scan.frame_id
                        or visual.size != size):
                    raise ValueError("Görsel sonuç kare ile eşleşmedi.")
                if any(hit.label not in CLASSES or not isfinite(hit.score) or not score_threshold(hit.label) <= hit.score <= 1
                       or require_box(hit.bounds, size) != hit.bounds for hit in visual.hits):
                    raise ValueError("Görsel tespit geçersiz.")
                findings_from_model = []
                for hit in visual.hits:
                    if hit.label not in self.policy.visual_categories:
                        continue
                    findings_from_model.append(geometric_finding(
                        scan.frame_id, hit.bounds, f"visual:{hit.label}", VISUAL_MODEL, hit.score))
                visual_hits = tuple(findings_from_model)
            except Exception:
                _log.warning("Görsel tespit doğrulaması başarısız (frame=%s)", scan.frame_id, exc_info=True)
                self.fail("Görsel tespit")
                return False

        yolo = scan.yolo
        yolo_hits = ()
        relocated_qrs: set[int] = set()
        if self.yolo:
            try:
                if (not isinstance(yolo, YoloResult) or yolo.error or yolo.frame_id != scan.frame_id
                        or yolo.size != size):
                    raise ValueError("YOLO görsel sonuç kare ile eşleşmedi.")
                if any(hit.label not in YOLO_CLASSES or not isfinite(hit.score)
                       or not yolo_score_threshold(hit.label) <= hit.score <= 1
                       or require_box(hit.bounds, size) != hit.bounds for hit in yolo.hits):
                    raise ValueError("YOLO görsel tespit geçersiz.")
                findings_from_yolo = []
                for hit in yolo.hits:
                    if hit.label not in self.policy.yolo_categories:
                        continue
                    findings_from_yolo.append(geometric_finding(
                        scan.frame_id, hit.bounds, f"yolo:{hit.label}", YOLO_MODEL, hit.score))
                previous = self._approved
                if (not yolo.reused and previous is not None and previous.raw is not None
                        and "qr_code" in self.policy.yolo_categories):
                    current_qr = tuple(hit.bounds for hit in yolo.hits if hit.label == "qr_code")
                    for prior in previous.protected:
                        if prior.category != "yolo:qr_code" or any(
                                contains(box, prior.source_bounds) for box in current_qr):
                            continue
                        box = track_scrolled_qr(previous.raw, scan.image, prior.source_bounds)
                        if box is not None:
                            relocated_qrs.add(id(prior))
                            if not any(contains(current, box) for current in current_qr):
                                findings_from_yolo.append(geometric_finding(
                                    scan.frame_id, box, prior.category, YOLO_MODEL, prior.ocr_confidence))
                yolo_hits = tuple(findings_from_yolo)
            except Exception:
                _log.warning("YOLO görsel tespit doğrulaması başarısız (frame=%s)", scan.frame_id, exc_info=True)
                self.fail("YOLO görsel tespit")
                return False

        image, texts = scan.image, scan.result.texts
        if regions is not None:
            try:
                image, texts = self._regional_input(scan, plan)
            except Exception:
                _log.debug("Bölgesel girdi birleştirmesi reddedildi (frame=%s)", scan.frame_id, exc_info=True)
                self._reject()
                return False

        try:
            for block in texts:
                if block.text.strip():
                    require_box(block.bounds, size)
            ocr = replace(scan.result, texts=texts) if regions is not None else scan.result
            findings = analyze_sensitive(pending.frame_id, ocr, size, SensitiveConfig(padding=0), image=scan.image)
            if findings.ocr_failed:
                raise ValueError("Hassas veri analizi başarısız.")
            if scan.evidence_texts:
                if plan is None or not plan.evidence or scan.regional or any(
                        require_box(block.bounds, size) != block.bounds or
                        not any(contains(box, block.bounds) for box in plan.evidence) for block in scan.evidence_texts):
                    raise ValueError("OCR yeniden analiz geometrisi geçersiz.")
                extra = analyze_sensitive(pending.frame_id, replace(ocr, texts=scan.evidence_texts), size,
                                          SensitiveConfig(padding=0), image=scan.image)
                findings = replace(findings, findings=_merge_context_findings(findings.findings, extra.findings, size, self.policy))
            partial = _partial_iban_rows(scan.frame_id, texts, findings.findings)
            partial += _iban_table_fragments(scan.frame_id, texts, (*findings.findings, *partial), size)
            if partial:
                findings = replace(findings, findings=(*findings.findings, *partial))
            if visual_hits:
                public_labels = _public_bank_labels(texts, findings.findings)
                fresh_regions = regions if regions is not None else ((0, 0, *size),)
                visual_hits = tuple(
                    hit for hit in visual_hits
                    if not _visual_box_is_public_label(hit, public_labels)
                    and not _visual_conflicts_with_ocr(hit, scan.result.texts, scan.image, fresh_regions)
                    and not _visual_email_on_empty_background(hit, scan.image)
                )
                findings = replace(findings, findings=_combine_visual_iban_hits(
                    findings.findings, visual_hits, size, self.policy))
            if yolo_hits:
                findings = replace(findings, findings=(*findings.findings, *yolo_hits))
            fields, field_ms = (), 0.0
            if self.smart_fields:
                fields_started = perf_counter()
                fields = tuple(field for field in find_fields(scan.frame_id, scan.image, texts)
                               if not _field_already_masked(field, findings.findings, scan.image, self.policy))
                field_ms = (perf_counter() - fields_started)*1000
            findings = replace(findings, findings=(*findings.findings, *fields))
        except Exception:
            _log.warning("Hassas veri tespiti başarısız (frame=%s)", scan.frame_id, exc_info=True)
            self.fail("tespit")
            return False
        if findings.frame_id != pending.frame_id:
            self._reject()
            return False
        current_findings = findings.findings
        if not clear_scene_return:
            findings = self._stable_protections(scan, findings, plan)
        protected = tuple(hit for hit in findings.findings if self.policy.accepts(hit))
        if (not clear_scene_return and any(span.needs_location for hit in protected for span in hit.sources)
                and self._approved is not None and self._approved.raw is not None and not (plan and plan.shift)):
            previous = self._approved
            unchanged = tuple(
                replace(hit, frame_id=scan.frame_id) for hit in previous.protected
                if any(span.value_box is not None or span.block.words is not None for span in hit.sources)
                and any(current.category == hit.category and current.value == hit.value
                        and contains(current.source_bounds, hit.source_bounds)
                        and np.array_equal(region_view(previous.raw, current.source_bounds),
                                           region_view(scan.image, current.source_bounds))
                        for current in protected if any(span.needs_location for span in current.sources))
            )
            if unchanged:
                findings = replace(findings, findings=_merge_context_findings(findings.findings, unchanged, size, self.policy))
                protected = tuple(hit for hit in findings.findings if self.policy.accepts(hit))
        unlocated = next((span for hit in protected for span in hit.sources if span.needs_location), None)
        location_reused = ()
        if unlocated is not None and not scan.regional and not (plan and plan.shift):
            previous = self._approved
            if previous is not None and previous.raw is not None:
                reused = {}
                used_priors = set()
                for hit in protected:
                    if not any(span.needs_location for span in hit.sources):
                        continue
                    candidates = [
                        prior for prior in previous.protected
                        if prior.category == hit.category and hit.value and prior.value.startswith(hit.value)
                        and all(not span.needs_location for span in prior.sources)
                        and all(any(intersection_area(span.block.bounds, old.bounds) for old in prior.sources)
                                for span in hit.sources)
                    ]
                    if len(candidates) != 1 or id(candidates[0]) in used_priors:
                        break
                    used_priors.add(id(candidates[0]))
                    reused[id(hit)] = replace(candidates[0], frame_id=scan.frame_id)
                else:
                    resolved = tuple(reused.get(id(hit), hit) for hit in protected)
                    boxes = tuple(box for hit in resolved for box in mask_regions(hit, size, self.policy))
                    if covered(pixel_changes(previous.raw, scan.image), boxes):
                        findings = replace(findings, findings=tuple(
                            reused.get(id(hit), hit) for hit in findings.findings))
                        protected = resolved
                        location_reused = tuple(reused.values())
                        unlocated = None
        if unlocated is not None:
            if self._allow_unverified_guards:
                if scan.regional:
                    self._reject()
                    return False
                # Mask the full OCR block for any unlocated value instead of freezing the stream.
                def _widen(hit: SensitiveFinding) -> SensitiveFinding:
                    if not any(span.needs_location for span in hit.sources):
                        return hit
                    return replace(hit, sources=tuple(
                        replace(span, value_box=span.block.bounds, needs_location=False)
                        if span.needs_location else span for span in hit.sources))
                findings = replace(findings, findings=tuple(_widen(hit) for hit in findings.findings))
                protected = tuple(_widen(hit) for hit in protected)
                unlocated = None
            else:
                self._coverage_diagnostic(scan, plan, protected, "value_location_unverified",
                                          focus=unlocated.block.bounds, motion_validation="not_requested", accepted=False)
                self._remember_coverage_retry(scan, plan, unlocated.block.bounds)
                self.fail("Hassas değer konumu")
                return False
        if plan is not None and plan.shift is not None:
            moved = self._moved_sources(scan.image, plan.shift)
            # Independent boxes can be carried when all of their source pixels and
            # (for controls) label pixels have matched the new location exactly.
            reused = tuple(geometric_finding(scan.frame_id, translate(prior.source_bounds, plan.shift), prior.category,
                                              prior.basis, prior.ocr_confidence,
                                              moved_label(prior, plan.shift))
                           for prior, boxes in (moved or ()) if prior.basis in (VISUAL_MODEL, YOLO_MODEL, INPUT_FIELD)
                           and not any(all(any(contains(mask, box) for mask in mask_regions(hit, size, self.policy)) for box in boxes)
                                       for hit in protected))
            if reused:
                protected = (*protected, *reused)
                findings = replace(findings, findings=(*findings.findings, *reused))
            if moved is None or any(not any(
                    (prior.basis in (VISUAL_MODEL, YOLO_MODEL, INPUT_FIELD)
                     or (hit.category == prior.category and hit.value == prior.value))
                    and all(any(contains(mask, box) for mask in (
                        mask_regions(hit, size, self.policy) if prior.basis in (VISUAL_MODEL, YOLO_MODEL, INPUT_FIELD) else
                        tuple(span.bounds for span in hit.sources) if any(span.value_box is not None for span in hit.sources)
                        else (hit.source_bounds,))) for box in boxes)
                    for hit in protected)
                    for prior, boxes in moved):
                self._coverage_diagnostic(scan, plan, protected, "shifted_source_uncovered",
                                          motion_validation="old_sources_mismatch" if moved is None else "shifted_masks_incomplete")
                self._reject()
                return False
        elif regions is not None and self._approved is not None and not clear_scene_return:
            ibans = tuple(hit for hit in protected if hit.category == Category.IBAN and hit.status == Status.VERIFIED)
            # A cropped scan alone cannot clear a known IBAN when its context disappears.
            for prior in self._approved.protected:
                if prior.category != Category.IBAN or prior.status != Status.VERIFIED:
                    continue
                affected = any(intersection_area(span.block.bounds, region)
                               for span in (*prior.sources, *prior.label_sources) for region in regions)
                if affected and not any(intersection_area(old.block.bounds, new.block.bounds)
                                        for old in prior.sources for hit in ibans for new in hit.sources):
                    self._coverage_diagnostic(scan, plan, protected, "regional_iban_unverified",
                                              motion_validation="not_requested")
                    self._reject()
                    return False
        carried_anchors = []
        coverage_anchors = ()
        try:
            retained = () if clear_scene_return else self._known_protected_view(scan, protected)
            if retained is None:
                retained = self._retained_protections(scan, protected, plan, retained_anchors=carried_anchors)
            coverage_anchors = tuple(carried_anchors)
        except UnverifiedCoverage as error:
            retained, alignment = self._full_scan_proves_old_areas(scan, protected)
            if retained is None:
                retained, coverage_anchors = self._local_recovery(scan, plan, protected)
            self._coverage_diagnostic(scan, plan, protected, error.condition, focus=error.box,
                                      motion_validation=alignment, accepted=retained is not None,
                                      local_recovery=bool(coverage_anchors),
                                      recheck="context_attempt" if plan and plan.evidence else "context_available")
            if retained is None:
                if scan.regional:
                    # Escalate regional coverage miss directly to a full scan without flashing an error.
                    self._reject()
                    return False
                if self._allow_unverified_guards:
                    retained, coverage_anchors = self._fallback_carry_previous_masks(scan, protected)
                else:
                    self.fail("Hassas alan kapsamı")
                    self._remember_coverage_retry(scan, plan, error.box)
                    return False
        except (ValueError, cv2.error):
            self._force_full = True
            self._coverage_diagnostic(scan, plan, protected, "invalid_coverage_geometry", motion_validation="not_available")
            if scan.regional:
                self._reject()
                return False
            if self._allow_unverified_guards:
                retained, coverage_anchors = self._fallback_carry_previous_masks(scan, protected)
            else:
                self.fail("Hassas alan kapsamı")
                return False
        try:
            retained, coverage_anchors, replacements = self._recheck_iban_guards(
                scan, plan, protected, retained, coverage_anchors)
        except (ValueError, cv2.error):
            replacements = {}
        if coverage_anchors and not self._allow_unverified_guards:
            # The last approved frame remains visible while OCR rechecks the area.
            focus = coverage_anchors[0][0].source_bounds
            self._coverage_diagnostic(scan, plan, protected, "unverified_guard_disabled",
                                      focus=focus, accepted=False)
            self.fail("Hassas alan kapsamı")
            self._remember_coverage_retry(scan, plan, focus)
            return False
        if retained:
            protected = (*protected, *retained)
            findings = replace(findings, findings=(*findings.findings, *retained))
        if replacements:
            protected = tuple(replacements.get(id(hit), hit) for hit in protected)
            findings = replace(findings, findings=tuple(replacements.get(id(hit), hit) for hit in findings.findings))
        detection_done = perf_counter() if plan else None

        try:
            transition_hits = (() if clear_scene_return
                               else self._screen_transition(scan, protected, plan, frozenset(relocated_qrs)))
            # A verified account column may be visible up to the viewport edge
            # even when the OCR boxes start below the first clipped glyph.
            edge_hits = tuple(hit for hit in _iban_viewport_edges(scan.frame_id, protected, scan.image, texts)
                              if self.policy.accepts(hit))
            render_hits = {}
            for hit, _ in coverage_anchors:
                bounds = self._guard_render_bounds(image, hit)
                if bounds is not None:
                    span, = hit.sources
                    # Keep the full original anchor for later frames. Only the
                    # current frame's proven clear rows are omitted from painting.
                    render_hits[id(hit)] = replace(hit, sources=(replace(span, value_box=bounds),))
            render_findings = (replace(findings, findings=tuple(render_hits.get(id(hit), hit) for hit in findings.findings))
                               if render_hits else findings)
            if transition_hits or edge_hits:
                render_findings = replace(render_findings,
                                          findings=(*render_findings.findings, *transition_hits, *edge_hits))
            if regions is None:
                masked = mask_frame(image, render_findings, size, self.policy)
            else:
                masked = mask_frame(image, render_findings, size, self.policy, owned=True)
            require_image(masked.image, size)
            if np.shares_memory(masked.image, scan.image):
                raise ValueError("Maskeleme çıktısı kaynak kareyi paylaşıyor.")
            for box in (*self.manual_masks, *self.proactive_masks):
                x, y, width, height = require_box(box, size)
                masked.image[y:y + height, x:x + width] = 0
            masked.image.setflags(write=False)
            masking_done = perf_counter() if plan else None
            regional_cache = self.regional is not None and self.regional.enabled
            raw = None
            if regional_cache or protected:
                # The OCR worker has already made and sealed a private snapshot.
                if scan.owns_image and scan.image.flags.owndata and not scan.image.flags.writeable:
                    raw = scan.image
                else:
                    raw = scan.image.copy()
                    raw.setflags(write=False)
        except Exception:
            _log.warning("Maskeleme adımı başarısız (frame=%s)", scan.frame_id, exc_info=True)
            self.fail("maskeleme")
            return False

        published_at = perf_counter()
        update_ms = (published_at - self._approved.published_at) * 1000 if self._approved else None
        times = (PipelineTimes(pending.captured_done_at, plan.compared_at, scan.started_at, scan.finished_at,
                               detection_done, masking_done, published_at) if plan else None)
        reused = size[0] * size[1] - sum(w*h for _, _, w, h in regions) if plan and plan.shift and regions else 0
        metrics = SafeMetrics(masked.count + len(self.manual_masks) + len(self.proactive_masks), findings.elapsed_ms, masked.elapsed_ms,
                              (published_at - started) * 1000,
                              (published_at - pending.captured_at) * 1000, update_ms, scan.result.elapsed_ms,
                              "regional" if regions is not None else "full", plan.reason if plan else "full", times,
                              len(protected), plan.motion_ms if plan else 0.0, reused,
                              sum(w*h for w, h in scan.result.input_sizes), visual.elapsed_ms if self.visual else 0.0, field_ms)
        metrics = replace(metrics, guarded_count=len(coverage_anchors), context_ocr_ms=scan.evidence_ms,
                          visual_reused=bool(self.visual and visual.reused),
                          plan_ms=plan.plan_ms if plan else 0.0,
                          yolo_ms=yolo.elapsed_ms if self.yolo else 0.0,
                          yolo_reused=bool(self.yolo and yolo.reused))
        if regional_cache:
            full_at = self._cache.full_at if regions is not None and self._cache else published_at
            if clear_scene_return:
                full_at = self._last_clear_scene[1].full_at
            # Stable masks can retain older OCR objects while the cache contains the current scan.
            protected_source_blocks = {span.block for hit in (*protected, *current_findings) if self.policy.accepts(hit)
                                       for span in (*hit.sources, *hit.label_sources)}
            blocks = frozenset(text for text in texts if text in protected_source_blocks)
            self._cache = Cache(texts, full_at, blocks)
        retained_ids = {id(hit) for hit in (*retained, *location_reused)}
        anchor_ids = {id(hit) for hit, _ in coverage_anchors}
        details = []
        for hit in protected:
            if id(hit) in anchor_ids:
                origin = "guarded"
            elif id(hit) in retained_ids:
                origin = "retained"
            else:
                origin = {VISUAL_MODEL: "visual_model", YOLO_MODEL: "yolo_model", INPUT_FIELD: "input_field"}.get(
                    hit.basis, "ocr_or_cache")
            details.extend(MaskDetail(box, hit.category, origin, hit.status)
                           for box in mask_regions(render_hits.get(id(hit), hit), size, self.policy))
        details.extend(MaskDetail(box, hit.category, "retained", hit.status)
                       for hit in transition_hits for box in mask_regions(hit, size, self.policy))
        details.extend(MaskDetail(box, hit.category, "guarded", hit.status)
                       for hit in edge_hits for box in mask_regions(hit, size, self.policy))
        details.extend(MaskDetail(box, None, "manual") for box in self.manual_masks)
        details.extend(MaskDetail(box, None, "proactive") for box in self.proactive_masks)
        if self.diagnostic is not None:
            origins = {}
            for detail in details:
                origins.setdefault(detail.origin, []).append(detail.bounds)
            self._coverage_diagnostic(scan, plan, protected, "approved", accepted=True,
                                      motion_validation="verified" if plan and plan.shift else "not_requested",
                                      plan_reason=metrics.reason, mask_count=metrics.mask_count, mask_origins=origins,
                                      context_ocr_ms=metrics.context_ocr_ms, visual_ms=metrics.visual_ms,
                                      visual_reused=metrics.visual_reused, yolo_ms=metrics.yolo_ms,
                                      yolo_reused=metrics.yolo_reused)
        self._approved = Approved(pending.frame_id, masked.image, metrics, published_at, pending.captured_at,
                                  raw, protected, coverage_anchors, tuple(details), bool(transition_hits))
        if not scan.regional and not protected and not transition_hits and not self.manual_masks and not self.proactive_masks:
            clear = replace(self._approved, raw=masked.image)
            self._last_clear_scene = (clear, Cache(texts, published_at, frozenset()))
        if not scan.regional and not coverage_anchors and raw is not None and protected:
            self._last_unguarded = raw, protected
        self._show_approved = True
        self._last_shift = plan.shift if plan else None
        self._force_full = False
        self._coverage_retries.clear()
        self._pending = self._black = None
        self.state = FrameState.PROCESSED
        self._failure = None
        return True

    def _remember_coverage_retry(self, scan: Scan, plan: Plan | None, focus: Rectangle) -> None:
        self._force_full = True
        if not scan.regional and not (plan and plan.retry_frame is not None):
            context = max(24, self.regional.context if self.regional else 48)
            region = clip(focus, self._size, context * 2)
            scene = self._is_iban_scene_change(scan.image)
            self._coverage_retries.insert(0, CoverageRetry(scan.frame_id, scan.image.copy(), focus, region,
                                                         perf_counter() + .15, False, scene))
            del self._coverage_retries[3:]

    def coverage_snapshot(self) -> "SafeFrameManager | None":
        plan = self._pending.plan if self._pending else None
        if plan is None or plan.reason not in ("coverage_scene_check", "coverage_scene_retry", "iban_guard_recheck"):
            return None
        # Captured images, findings and OCR cache entries are immutable here.
        snapshot = copy(self)
        snapshot._coverage_retries = self._coverage_retries.copy()
        return snapshot

    def _can_compose_interim(self) -> bool:
        return self.state != FrameState.FAILED and self._failure is None

    def _interim_enabled(self) -> bool:
        return bool(self.regional and self.regional.enabled and self.regional.motion and self._cache)

    def interim_snapshot(self) -> "SafeFrameManager | None":
        previous = self._approved
        if (not self._show_approved or not self._can_compose_interim() or self.manual_masks or self.source is None
                or not self._interim_enabled() or not previous or previous.raw is None):
            return None
        # Approved pixels, raw reference, OCR cache, policy and regional settings are immutable.
        snapshot = copy(self)
        snapshot._pending = None
        snapshot._coverage_retries = ()
        snapshot._last_clear_scene = None
        snapshot._last_unguarded = None
        snapshot._black = None
        return snapshot

    def interim_valid_for(self, base_frame_id: int, source: CaptureSource, size: tuple[int, int],
                          policy: MaskPolicy, regional: RegionalConfig | None) -> bool:
        previous = self._approved
        return (self._show_approved and self._can_compose_interim() and not self.manual_masks
                and self.source == source and self._size == size
                and self.policy == policy and self.regional == regional
                and self._interim_enabled() and previous is not None
                and previous.raw is not None and previous.frame_id == base_frame_id)

    def interim_output(self, image: Image, captured_at: float, plan: Plan | None) -> SafeOutput | None:
        previous = self._approved
        if (not self._show_approved or not self._can_compose_interim() or self.manual_masks
                or not self._interim_enabled() or not previous or previous.raw is None
                or previous.raw.shape != image.shape or captured_at <= previous.captured_at):
            return None
        shift = plan.shift if plan and plan.base_id == previous.frame_id else None
        texts = self._cache.texts if self._cache else ()
        has_visual_masks = any(detail.category and isinstance(detail.category, str)
                               and detail.category.startswith(("yolo:", "visual:")) for detail in previous.masks)
        pixels = scroll_preview(previous.raw, previous.image, image, texts, shift,
                                stationary_only=has_visual_masks)
        if pixels is None:
            return None
        if (not isinstance(pixels, np.ndarray) or pixels.shape != previous.image.shape or pixels.dtype != np.uint8
                or pixels.flags.writeable or not pixels.flags.c_contiguous
                or np.shares_memory(pixels, image) or np.shares_memory(pixels, previous.raw)):
            return None
        if self.proactive_masks:
            size = (pixels.shape[1], pixels.shape[0])
            overlay = pixels.copy()
            for box in self.proactive_masks:
                x, y, width, height = require_box(box, size)
                overlay[y:y + height, x:x + width] = 0
            overlay.setflags(write=False)
            pixels = overlay
        return SafeOutput(pixels, self.state, previous.frame_id, captured_at=captured_at, published_at=perf_counter())

    def output(self) -> SafeOutput:
        pending_id = self._pending.frame_id if self._pending is not None else None
        if self._approved is not None and self._show_approved:
            image = self._approved.image
            published_at = self._approved.published_at
            masks = self._approved.masks
            if self.proactive_masks:
                cached = self._proactive_overlay
                if cached is not None and cached[0] == self._approved.frame_id and cached[1] == self.proactive_masks:
                    image, published_at = cached[2], cached[3]
                else:
                    overlay = image.copy()
                    for box in self.proactive_masks:
                        x, y, width, height = require_box(box, self._size)
                        overlay[y:y + height, x:x + width] = 0
                    overlay.setflags(write=False)
                    published_at = max(published_at, perf_counter())
                    self._proactive_overlay = (self._approved.frame_id, self.proactive_masks, overlay, published_at)
                    image = overlay
                existing = {detail.bounds for detail in masks if detail.origin == "proactive"}
                extra = tuple(MaskDetail(box, None, "proactive") for box in self.proactive_masks if box not in existing)
                if extra:
                    masks = (*masks, *extra)
            elif self._proactive_overlay is not None:
                self._proactive_overlay = None
            return SafeOutput(image, self.state, self._approved.frame_id, pending_id,
                              self._approved.metrics, self._failure, self._approved.captured_at,
                              published_at, masks)
        if self._black is None:
            width, height = self._size
            self._black = np.zeros((height, width, 3), dtype=np.uint8)
            self._black.setflags(write=False)
        return SafeOutput(self._black, self.state, pending_id=pending_id, failure=self._failure)
