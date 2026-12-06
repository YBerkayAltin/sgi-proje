from dataclasses import dataclass, field, replace
from collections.abc import Callable
from enum import StrEnum
from math import isfinite
from time import perf_counter

import cv2
import numpy as np

from change_detection import Rectangle
from config import SensitiveConfig
from masking import MaskPolicy, mask_frame, mask_regions, require_box, require_image
from ocr import Image, OcrText
from ocr_worker import Scan
from regional import (Plan, RegionalConfig, choose_regions, contains, covered, crosses_margin, motion_candidate,
                      motion_input, pixel_changes, region_view, translate, verified_motion_hint)
from sensitive import INPUT_FIELD, VISUAL_MODEL, SensitiveFinding, analyze_sensitive, clip, geometric_finding, intersection_area
from sensitive_rules import Category, Status
from smart_fields import field_interior, find_fields
from visual_pii import CLASSES, THRESHOLD, VisualResult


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


@dataclass(frozen=True)
class Cache:
    texts: tuple[OcrText, ...]
    full_at: float
    protected_blocks: frozenset[int]


@dataclass(frozen=True)
class CoverageRetry:
    frame_id: int
    image: Image = field(repr=False)
    region: Rectangle
    ready_at: float
    exhausted: bool


class UnverifiedCoverage(ValueError):
    def __init__(self, box: Rectangle, condition: str):
        self.box, self.condition = box, condition
        super().__init__(condition)


def _flat_panel_boundary(image: Image, box: Rectangle) -> bool:
    # Check beyond the old text box so that a glyph edge inside it is insufficient.
    x, y, w, h = box
    expanded = clip(box, image.shape[1::-1], 2)
    if expanded is None or expanded[2] <= w or expanded[3] <= h:
        return False
    area = region_view(image, expanded)
    first = np.all(area == area[0, 0], axis=2)
    other = area[~first]
    if not len(other) or not np.all(other == other[0]):
        return False
    for colour in (first, ~first):
        rows, cols = np.nonzero(colour)
        top, bottom, left, right = rows.min(), rows.max(), cols.min(), cols.max()
        if ((top == 0 or bottom == area.shape[0] - 1)
                and (left == 0 or right == area.shape[1] - 1)
                and (bottom - top + 1) * (right - left + 1) == len(rows)):
            return True
    return False


def _old_ink(area: Image) -> np.ndarray | None:
    for transposed, view in enumerate((area, area.swapaxes(0, 1))):
        edge = view[0]
        if np.array_equal(edge, view[-1]) and np.count_nonzero(np.any(edge[1:] != edge[:-1], axis=1)) <= 1:
            ink = np.any(view != edge, axis=2)
            return ink.T if transposed else ink
    return None


def _plain_gradient(area: Image) -> bool:
    # A monotonic background matching every row or column has no local glyphs.
    for view in (area, area.swapaxes(0, 1)):
        if np.all(view == view[0]):
            steps = np.diff(view[0].astype(np.int16), axis=0)
            if np.all(np.all(steps >= 0, axis=0) | np.all(steps <= 0, axis=0)):
                return True
    return False


def _interface_strokes(current: Image, previous: Image, box: Rectangle, visible: np.ndarray):
    """Identify stable strokes that continue from the OCR box into its surroundings."""
    x, y, w, h = box
    expanded = clip(box, current.shape[1::-1], max(12, 3*h))
    a, b, u, v = expanded
    if u == w and v == h:
        return None, None
    area = region_view(current, expanded)
    before = region_view(previous, expanded)
    inner = region_view(current, box)
    pixels = inner[visible]
    # The background of a cleared field has one dominant colour. Every exposed
    # departure must be part of a continuous UI line present in both frames.
    palette, counts = np.unique(pixels, axis=0, return_counts=True)
    best = int(counts.argmax())
    if counts[best] * 2 <= len(pixels):
        return None, None
    foreground = np.any(area != palette[best], axis=2)
    stable = foreground & np.all(area == before, axis=2)
    strokes = np.zeros_like(stable)
    _, _, components, _ = cv2.connectedComponentsWithStats(stable.astype(np.uint8))
    for left, top, width, height, _ in components[1:]:
        if width < max(20, w // 2) or height < 10 or width < 2 * height:
            continue
        rect = stable[top:top+height, left:left+width]
        if (np.all(rect[0]) and np.all(rect[-1]) and np.all(rect[:, 0]) and np.all(rect[:, -1])):
            border = strokes[top:top+height, left:left+width]
            border[0, :] = border[-1, :] = True
            border[:, 0] = border[:, -1] = True
    for axis, (lines, accepted, offset, size) in enumerate(((stable, strokes, x-a, w), (stable.T, strokes.T, y-b, h))):
        for line, target in zip(lines, accepted, strict=True):
            edges = np.flatnonzero(np.diff(line, prepend=False, append=False))
            for start, end in edges.reshape(-1, 2):
                if (end - start >= max(12, size//2) and (start <= offset-3 or end >= offset+size+3)
                        and (axis == 0 or np.any(target[start:end]))):
                    target[start:end] = True
    return strokes[y-b:y-b+h, x-a:x-a+w], palette[best]


def _inline_label_box(prior: SensitiveFinding, scan: Scan, previous: Image, box: Rectangle,
                      plan: Plan | None) -> Rectangle | None:
    if not prior.label_sources:
        return None
    if scan.regional and (plan is None or plan.shift is not None
                          or not any(contains(region, box) for region in plan.regions or ())):
        return None
    x, y, w, h = box
    for span in prior.label_sources:
        if span.block.bounds != box or span.block.text[:span.start].strip():
            continue
        label = span.block.text[span.start:span.end].casefold()
        old_suffix = span.block.text[span.end:].lstrip()
        if not old_suffix.startswith((":", "=")):
            continue
        for text in (*scan.result.texts, *scan.evidence_texts):
            value = text.text.strip().casefold()
            if not value.endswith(old_suffix[0]) or value[:-1].rstrip() != label:
                continue
            a, b, u, v = text.bounds
            left, top, right, bottom = max(x, a), max(y, b), a + u, min(y + h, b + v)
            if abs(a - x) > min(h, v) / 3 or not left < right < x + w or bottom - top < min(h, v) * .75:
                continue
            if not np.array_equal(region_view(previous, text.bounds), region_view(scan.image, text.bounds)):
                continue
            remainder_box = (right, y, x + w - right, h)
            remainder = region_view(scan.image, remainder_box)
            if np.array_equal(region_view(previous, remainder_box), remainder):
                continue
            if _plain_gradient(remainder):
                return left, top, right - left, bottom - top
            show = np.ones(remainder.shape[:2], dtype=bool)
            strokes, background = _interface_strokes(scan.image, previous, remainder_box, show)
            if strokes is not None and not np.any(~strokes & np.any(remainder != background, axis=2)):
                return left, top, right - left, bottom - top
    return None


def _recognized_replacement(prior: SensitiveFinding, scan: Scan, box: Rectangle, show: np.ndarray,
                            before: np.ndarray, after: np.ndarray, background=None) -> bool:
    old_value = "".join(char for char in prior.value.casefold() if char.isalnum())
    if len(old_value) < 4:
        return False
    old_ink, new_ink = _old_ink(before), _old_ink(after)
    if background is not None:
        old_foreground, new_foreground = np.any(before != background, axis=2), np.any(after != background, axis=2)
        if all(np.count_nonzero(item & show) * 2 < np.count_nonzero(show) for item in (old_foreground, new_foreground)):
            old_ink, new_ink = old_foreground, new_foreground
    if old_ink is None or new_ink is None or not np.any(old_ink & show):
        return False
    visible_ink = new_ink & show
    if not np.any(old_ink & show & ~new_ink):
        return False
    x, y, w, h = box
    recognized = np.zeros((h, w), dtype=bool)
    for block in (*scan.result.texts, *scan.evidence_texts):
        if not block.text.strip():
            continue
        a, b, u, v = block.bounds
        left, top = max(a, x), max(b, y)
        right, bottom = min(a + u, x + w), min(b + v, y + h)
        if left < right and top < bottom:
            new_value = "".join(char for char in block.text.casefold() if char.isalnum())
            if any(old_value[i:i + 4] in new_value for i in range(len(old_value) - 3)):
                return False
            if len(new_value) >= 4:
                recognized[top-y:bottom-y, left-x:right-x] = True
    if not np.any(visible_ink) or np.any(visible_ink & ~recognized):
        return False
    # OCR gives positive evidence of current content. Each visible component must
    # also change shape or position, even if the old value was recoloured.
    count, components = cv2.connectedComponents(visible_ink.astype(np.uint8), connectivity=8)
    changed = np.bincount(components[visible_ink & ~old_ink], minlength=count)
    return bool(np.all(changed[1:] > 0))


def moved_label(prior: SensitiveFinding, shift: tuple[int, int]):
    if not prior.label_sources:
        return None
    block = prior.label_sources[0].block
    dx, dy = shift
    words = tuple(replace(word, bounds=translate(word.bounds, shift)) for word in block.words) if block.words is not None else None
    return replace(block, bounds=translate(block.bounds, shift),
                   polygon=tuple((x+dx, y+dy) for x, y in block.polygon), words=words)


def _merge_context_findings(primary, secondary):
    # A retry may separate a value that the full scan saw as part of a line.
    # Only replace that geometry when the same value has a unique local match.
    merged = list(primary)
    for index, hit in enumerate(primary):
        if not any(span.needs_location for span in hit.sources):
            continue
        matches = [other for other in secondary if other.category == hit.category and other.value == hit.value
                   and not any(span.needs_location for span in other.sources)
                   and contains(hit.source_bounds, other.source_bounds)]
        if len(matches) == 1:
            merged[index] = matches[0]
    return (*merged, *(hit for hit in secondary if hit not in merged))


class SafeFrameManager:
    """Owns the publishable image. The capture loop owns submissions and calls it serially."""

    def __init__(self, source: CaptureSource, policy: MaskPolicy = MaskPolicy(), *, ocr_scale: float = 1,
                 regional: RegionalConfig | None = None, visual: bool = False, smart_fields: bool = False,
                 diagnostic: Callable | None = None):
        self.policy = policy
        self.ocr_scale = ocr_scale
        self.regional = regional
        self.visual = visual
        self.smart_fields = smart_fields
        self.diagnostic = diagnostic
        self.manual_masks: tuple[Rectangle, ...] = ()
        self.source: CaptureSource | None = source
        self._size = source.size
        self.state = FrameState.WAITING
        self._pending: Pending | None = None
        self._last_id: int | None = None
        self._approved: Approved | None = None
        self._show_approved = True
        self._black: Image | None = None
        self._failure: str | None = None
        self._cache: Cache | None = None
        self._force_full = False
        self._coverage_retries: list[CoverageRetry] = []
        self._last_shift: tuple[int, int] | None = None

    def change_source(self, source: CaptureSource | None) -> None:
        if source == self.source:
            return
        self.source = source
        self.manual_masks = ()
        if source is not None:
            self._size = source.size
        self._pending = self._approved = self._black = None
        self._show_approved = True
        self._cache = None
        self._force_full = False
        self._coverage_retries.clear()
        self._last_shift = None
        self._failure = None
        self.state = FrameState.STALE

    @property
    def approved(self) -> Approved | None:
        return self._approved

    @property
    def retry_pending(self) -> bool:
        return bool(self._coverage_retries)

    def invalidate_cache(self) -> None:
        self._cache = None
        self._force_full = True
        self._coverage_retries.clear()

    def restart(self, approved: Approved | None, *, visible: bool = True) -> None:
        self._approved = approved
        self._show_approved = visible
        self._pending = None
        self._failure = None
        self.state = FrameState.WAITING
        self._cache = None
        self._force_full = approved is not None
        self._coverage_retries.clear()
        self._last_shift = None

    def plan(self, image: Image, now: float | None = None) -> Plan:
        now = perf_counter() if now is None else now
        retry = next((item for item in self._coverage_retries if np.array_equal(image, item.image)), None)
        if retry is not None:
            if retry.exhausted:
                decision = Plan((), "coverage_retry_exhausted")
            elif now < retry.ready_at:
                decision = Plan((), "coverage_retry_wait")
            else:
                decision = Plan(None, "coverage_context_retry", evidence=(retry.region,), retry_frame=retry.frame_id)
        elif self.regional is None or not self.regional.enabled:
            decision = Plan(None, "full_only")
        elif self._force_full:
            decision = Plan(None, "recovery")
        elif self._cache is None or self._approved is None or self._approved.raw is None:
            decision = Plan(None, "initial")
        elif now - self._cache.full_at >= self.regional.full_interval:
            decision = Plan(None, "periodic")
        else:
            try:
                require_image(image, self._size)
                changes = pixel_changes(self._approved.raw, image)
                if self._approved.coverage_anchors and cv2.countNonZero(changes):
                    # A redraw can touch only part of the old mask. Full input avoids
                    # copying its unchanged black edges from the previous preview.
                    decision = Plan(None, "guarded_area_recheck")
                else:
                    decision = (self._plan_motion(image, changes) if self.regional.motion and cv2.countNonZero(changes)
                                else choose_regions(changes, self._cache.texts, self.regional))
            except Exception:
                decision = Plan(None, "coverage")
        return replace(decision, compared_at=perf_counter(), base_id=self._approved.frame_id if self._approved else None)

    def _coverage_diagnostic(self, scan: Scan, plan: Plan | None, protected, condition, **details):
        if self.diagnostic is None:
            return
        prior = self._approved
        self.diagnostic("coverage", frame_id=scan.frame_id, approved_id=prior.frame_id if prior else None,
                        approved_age_ms=round((perf_counter()-prior.captured_at)*1000) if prior else None,
                        old_masks=[box for hit in prior.protected for box in mask_regions(hit, self._size, self.policy)] if prior else [],
                        new_masks=[box for hit in protected for box in mask_regions(hit, self._size, self.policy)],
                        ocr_boxes=[block.bounds for block in scan.result.texts],
                        context_boxes=[block.bounds for block in scan.evidence_texts],
                        mode="regional" if scan.regional else "full", regions=plan.regions if plan else None,
                        condition=condition, shift=plan.shift if plan else None, **details)

    def _plan_motion(self, image: Image, unaligned: Image) -> Plan:
        assert self._approved is not None and self._approved.raw is not None and self._cache and self.regional
        started = perf_counter()
        before, texts = self._approved.raw, self._cache.texts
        motion_plan = None
        try:
            shift = self._last_shift
            if shift is None or not verified_motion_hint(before, image, texts, shift):
                shift = motion_candidate(before, image, texts)
            if shift is not None and self._moved_sources(image, shift) is not None:
                changes, translated = motion_input(before, image, texts, shift)
                plan = choose_regions(changes, translated, self.regional)
                if plan.regions:
                    motion_plan = replace(plan, reason="motion", shift=shift)
        except Exception:
            pass
        elapsed = (perf_counter() - started) * 1000
        if motion_plan is not None:
            area = sum(w*h for _, _, w, h in motion_plan.regions)
            if area < cv2.countNonZero(unaligned):
                return replace(motion_plan, motion_ms=elapsed)
        regular = choose_regions(unaligned, texts, self.regional)
        if motion_plan is not None and (regular.regions is None or area < sum(w*h for _, _, w, h in regular.regions)):
            regular = motion_plan
        return replace(regular, motion_ms=elapsed)

    def _moved_sources(self, image: Image, shift: tuple[int, int]):
        previous = self._approved
        assert previous is not None and previous.raw is not None
        moved = []
        for hit in previous.protected:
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
                                           (not self.regional or not self.regional.enabled or self._force_full))):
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
        if self._pending.plan is not None and self._pending.plan.retry_frame is not None:
            for index, retry in enumerate(self._coverage_retries):
                if retry.frame_id == self._pending.plan.retry_frame:
                    self._coverage_retries[index] = replace(retry, exhausted=True)
                    break
        return True

    def fail(self, step: str, *, reset_cache: bool = False) -> None:
        if reset_cache:
            self.invalidate_cache()
        if reset_cache or (self._pending and self._pending.plan and self._pending.plan.regions is not None):
            self._force_full = True
        self._pending = None
        self.state = FrameState.FAILED
        self._failure = step

    def _reject(self) -> None:
        if self._pending and self._pending.plan and self._pending.plan.regions is not None:
            self._force_full = True
        self._pending = None
        self.state = FrameState.STALE
        self._failure = None

    def _regional_input(self, scan: Scan, plan: Plan) -> tuple[Image, tuple[OcrText, ...]]:
        regions = plan.regions
        cache, previous = self._cache, self._approved
        if not regions or cache is None or previous is None or previous.raw is None or plan.base_id != previous.frame_id:
            raise ValueError("Bölgesel önbellek eşleşmedi.")
        if scan.result.regions != regions or any(require_box(box, self._size) != box for box in regions):
            raise ValueError("OCR kapsamı eşleşmedi.")
        cached = cache.texts
        changes = pixel_changes(previous.raw, scan.image) if plan.shift is None else None
        protected_ids = cache.protected_blocks
        if plan.shift is not None:
            if not self.regional or not self.regional.motion or self._moved_sources(scan.image, plan.shift) is None:
                raise ValueError("Önceki hassas alanın taşınması doğrulanamadı.")
            changes, cached = motion_input(previous.raw, scan.image, cache.texts, plan.shift)
            shifted_protected = {translate(text.bounds, plan.shift) for text in cache.texts if id(text) in protected_ids}
            protected_ids = {id(text) for text in cached if text.bounds in shifted_protected}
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
            consistent = overlaps and (id(text) not in protected_ids
                                       or any(item.text.split() == words for item in overlaps))
            source = translate(box, (-plan.shift[0], -plan.shift[1])) if plan.shift is not None else box
            if not consistent and np.array_equal(region_view(previous.raw, source), region_view(scan.image, box)):
                raise ValueError("Değişmeyen OCR bloğu doğrulanamadı.")

        if plan.shift is not None:
            return scan.image.copy(), (*retained, *current)
        image = previous.image.copy()
        for region in regions:
            region_view(image, region)[:] = region_view(scan.image, region)
        return image, (*retained, *current)

    def _retained_protections(self, scan: Scan, protected: tuple[SensitiveFinding, ...],
                              plan: Plan | None = None, *, guarded: list | None = None) -> tuple[SensitiveFinding, ...]:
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
            if not self.policy.accepts(prior):
                continue
            boxes = tuple(require_box(span.bounds, self._size) for span in prior.sources)
            exposed = [box for box in boxes if not any(contains(mask, box) for mask in current_masks)]
            if not exposed:
                continue
            reference = anchors.get(id(prior), previous.raw)
            if all(np.array_equal(region_view(reference, box), region_view(scan.image, box)) for box in boxes):
                inline_labels = tuple(span for span in prior.label_sources if span.block.bounds in boxes)
                retained.append(replace(prior, frame_id=scan.frame_id, label_sources=inline_labels))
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
                pixels = current[display]
                if not len(pixels) or np.all(pixels == pixels[0]):
                    continue
                background = None
                if not scan.regional:
                    expanded = clip(box, self._size, 2)
                    if expanded != box and _plain_gradient(region_view(scan.image, expanded)):
                        continue
                    strokes, dominant = _interface_strokes(scan.image, reference, box, display)
                    if strokes is not None and np.any(strokes & display):
                        display &= ~strokes
                        background = dominant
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
                if old_ink is not None and not np.any(same_pixels & old_ink):
                    rows, cols = np.nonzero(display)
                    top, bottom, left, right = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
                    visible_box = (x + left, y + top, right - left, bottom - top)
                    if _flat_panel_boundary(scan.image, visible_box):
                        continue
                    if not scan.regional and scan.result.texts and not np.any(same_pixels):
                        # A full scan can confirm a replacement of the entire old field. A recolour
                        # of its visible ink is still ambiguous, even when every BGR byte differs.
                        visible = np.s_[top:bottom, left:right]
                        new_ink = _old_ink(current[visible])
                        if new_ink is not None and not np.any(display[visible] & new_ink & old_ink[visible]):
                            continue
                condition = ("no_background_model" if old_ink is None else
                             "visible_old_foreground" if np.any(same_pixels & old_ink) else
                             "unverified_replacement")
                if guarded is None:
                    raise UnverifiedCoverage(box, condition)
                guarded.append((replace(prior, frame_id=scan.frame_id), reference))
                break
        return tuple(retained)

    def _local_recovery(self, scan, plan, protected):
        previous = self._approved
        if scan.regional or plan is None or not plan.evidence or previous is None or previous.raw is None:
            return None, ()
        guarded = []
        try:
            retained = self._retained_protections(scan, protected, plan, guarded=guarded)
        except (ValueError, cv2.error):
            return None, ()
        # Every changed pixel must be covered by a current mask or a mask we carry
        # into this output. A move that adds visible pixels outside those masks is unsafe.
        masks = tuple(box for hit in (*protected, *retained, *(hit for hit, _ in guarded))
                      for box in mask_regions(hit, self._size, self.policy))
        if guarded and covered(pixel_changes(previous.raw, scan.image), masks):
            return (*retained, *(hit for hit, _ in guarded)), tuple(guarded)
        return None, ()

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
            retained = tuple(geometric_finding(scan.frame_id, translate(prior.source_bounds, shift),
                                               prior.category, prior.basis, prior.ocr_confidence,
                                               moved_label(prior, shift))
                             for prior, boxes in moved if prior.basis in (VISUAL_MODEL, INPUT_FIELD)
                             and self.policy.accepts(prior)
                             and not all(any(contains(mask, box) for mask in masks) for box in boxes))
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
        expected_inputs = tuple((round(w * self.ocr_scale), round(h * self.ocr_scale)) for _, _, w, h in expected_regions)
        if (scan.result.input_sizes != expected_inputs
                or (scan.result.regions is not None and scan.result.regions != expected_regions)):
            self._reject()
            return False
        try:
            require_image(scan.image, size)
        except Exception:
            self._reject()
            return False

        visual = scan.visual
        visual_hits = ()
        if self.visual:
            try:
                if (not isinstance(visual, VisualResult) or visual.error or visual.frame_id != scan.frame_id
                        or visual.size != size):
                    raise ValueError("Görsel sonuç kare ile eşleşmedi.")
                if any(hit.label not in CLASSES or not isfinite(hit.score) or not THRESHOLD <= hit.score <= 1
                       or require_box(hit.bounds, size) != hit.bounds for hit in visual.hits):
                    raise ValueError("Görsel tespit geçersiz.")
                visual_hits = tuple(geometric_finding(scan.frame_id, hit.bounds, f"visual:{hit.label}",
                                                       VISUAL_MODEL, hit.score) for hit in visual.hits)
            except Exception:
                self.fail("Görsel tespit")
                return False

        image, texts = scan.image, scan.result.texts
        if regions is not None:
            try:
                image, texts = self._regional_input(scan, plan)
            except Exception:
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
                findings = replace(findings, findings=_merge_context_findings(findings.findings, extra.findings))
            fields, field_ms = (), 0.0
            if self.smart_fields:
                fields_started = perf_counter()
                fields = tuple(find_fields(scan.frame_id, scan.image, texts))
                field_ms = (perf_counter() - fields_started)*1000
            findings = replace(findings, findings=(*findings.findings, *visual_hits, *fields))
        except Exception:
            self.fail("tespit")
            return False
        if findings.frame_id != pending.frame_id:
            self._reject()
            return False
        protected = tuple(hit for hit in findings.findings if self.policy.accepts(hit))
        if (any(span.needs_location for hit in protected for span in hit.sources)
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
                findings = replace(findings, findings=_merge_context_findings(findings.findings, unchanged))
                protected = tuple(hit for hit in findings.findings if self.policy.accepts(hit))
        unlocated = next((span for hit in protected for span in hit.sources if span.needs_location), None)
        if unlocated is not None:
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
                           for prior, boxes in (moved or ()) if prior.basis in (VISUAL_MODEL, INPUT_FIELD)
                           and not any(all(any(contains(mask, box) for mask in mask_regions(hit, size, self.policy)) for box in boxes)
                                       for hit in protected))
            if reused:
                protected = (*protected, *reused)
                findings = replace(findings, findings=(*findings.findings, *reused))
            if moved is None or any(not any(
                    (prior.basis in (VISUAL_MODEL, INPUT_FIELD) or (hit.category == prior.category and hit.value == prior.value))
                    and all(any(contains(mask, box) for mask in (
                        mask_regions(hit, size, self.policy) if prior.basis in (VISUAL_MODEL, INPUT_FIELD) else
                        tuple(span.bounds for span in hit.sources) if any(span.value_box is not None for span in hit.sources)
                        else (hit.source_bounds,))) for box in boxes)
                    for hit in protected)
                    for prior, boxes in moved):
                self.fail("Taşınan hassas alan kapsamı")
                self._coverage_diagnostic(scan, plan, protected, "shifted_source_uncovered",
                                          motion_validation="old_sources_mismatch" if moved is None else "shifted_masks_incomplete")
                return False
        elif regions is not None and self._approved is not None:
            ibans = tuple(hit for hit in protected if hit.category == Category.IBAN and hit.status == Status.VERIFIED)
            # A cropped scan alone cannot clear a known IBAN when its context disappears.
            for prior in self._approved.protected:
                if prior.category != Category.IBAN or prior.status != Status.VERIFIED:
                    continue
                affected = any(intersection_area(span.block.bounds, region)
                               for span in (*prior.sources, *prior.label_sources) for region in regions)
                if affected and not any(intersection_area(old.block.bounds, new.block.bounds)
                                        for old in prior.sources for hit in ibans for new in hit.sources):
                    self.fail("IBAN kapsamı")
                    self._coverage_diagnostic(scan, plan, protected, "regional_iban_unverified",
                                              motion_validation="not_requested")
                    return False
        coverage_anchors = ()
        try:
            retained = self._retained_protections(scan, protected, plan)
        except UnverifiedCoverage as error:
            retained, alignment = self._full_scan_proves_old_areas(scan, protected)
            if retained is None:
                retained, coverage_anchors = self._local_recovery(scan, plan, protected)
            self._coverage_diagnostic(scan, plan, protected, error.condition, focus=error.box,
                                      motion_validation=alignment, accepted=retained is not None,
                                      local_recovery=bool(coverage_anchors),
                                      recheck="context_attempt" if plan and plan.evidence else "context_available")
            if retained is None:
                self.fail("Hassas alan kapsamı")
                self._remember_coverage_retry(scan, plan, error.box)
                return False
        except (ValueError, cv2.error):
            self.fail("Hassas alan kapsamı")
            self._force_full = True
            self._coverage_diagnostic(scan, plan, protected, "invalid_coverage_geometry", motion_validation="not_available")
            return False
        if retained:
            protected = (*protected, *retained)
            findings = replace(findings, findings=(*findings.findings, *retained))
        detection_done = perf_counter() if plan else None

        try:
            if regions is None:
                masked = mask_frame(image, findings, size, self.policy)
            else:
                masked = mask_frame(image, findings, size, self.policy, owned=True)
            require_image(masked.image, size)
            if np.shares_memory(masked.image, scan.image):
                raise ValueError("Maskeleme çıktısı kaynak kareyi paylaşıyor.")
            for box in self.manual_masks:
                x, y, width, height = require_box(box, size)
                masked.image[y:y + height, x:x + width] = 0
            masked.image.setflags(write=False)
            masking_done = perf_counter() if plan else None
            regional_cache = self.regional is not None and self.regional.enabled
            raw = scan.image.copy() if regional_cache or protected else None
            if raw is not None:
                raw.setflags(write=False)
        except Exception:
            self.fail("maskeleme")
            return False

        published_at = perf_counter()
        update_ms = (published_at - self._approved.published_at) * 1000 if self._approved else None
        times = (PipelineTimes(pending.captured_done_at, plan.compared_at, scan.started_at, scan.finished_at,
                               detection_done, masking_done, published_at) if plan else None)
        reused = size[0] * size[1] - sum(w*h for _, _, w, h in regions) if plan and plan.shift and regions else 0
        metrics = SafeMetrics(masked.count + len(self.manual_masks), findings.elapsed_ms, masked.elapsed_ms,
                              (published_at - started) * 1000,
                              (published_at - pending.captured_at) * 1000, update_ms, scan.result.elapsed_ms,
                              "regional" if regions is not None else "full", plan.reason if plan else "full", times,
                              len(protected), plan.motion_ms if plan else 0.0, reused,
                              sum(w*h for w, h in scan.result.input_sizes), visual.elapsed_ms if self.visual else 0.0, field_ms)
        if regional_cache:
            full_at = self._cache.full_at if regions is not None and self._cache else published_at
            blocks = frozenset(id(span.block) for hit in protected for span in (*hit.sources, *hit.label_sources))
            self._cache = Cache(texts, full_at, blocks)
        self._coverage_diagnostic(scan, plan, protected, "approved", accepted=True,
                                  motion_validation="verified" if plan and plan.shift else "not_requested")
        self._approved = Approved(pending.frame_id, masked.image, metrics, published_at, pending.captured_at,
                                  raw, protected, coverage_anchors)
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
            self._coverage_retries.insert(0, CoverageRetry(scan.frame_id, scan.image.copy(), region,
                                                         perf_counter() + .15, False))
            del self._coverage_retries[3:]

    def output(self) -> SafeOutput:
        pending_id = self._pending.frame_id if self._pending is not None else None
        if self._approved is not None and self._show_approved:
            return SafeOutput(self._approved.image, self.state, self._approved.frame_id, pending_id,
                              self._approved.metrics, self._failure, self._approved.captured_at,
                              self._approved.published_at)
        if self._black is None:
            width, height = self._size
            self._black = np.zeros((height, width, 3), dtype=np.uint8)
            self._black.setflags(write=False)
        return SafeOutput(self._black, self.state, pending_id=pending_id, failure=self._failure)
