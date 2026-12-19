from dataclasses import dataclass, replace

import cv2
import numpy as np

from change_detection import Rectangle
from masking import merge_boxes
from ocr import Image, OcrText
from sensitive import clip, cover, intersection_area


@dataclass(frozen=True)
class RegionalConfig:
    context: int = 48
    full_interval: float = 30.0
    max_regions: int = 8
    max_area: float = 0.40
    kernel: int = 5
    enabled: bool = True
    motion: bool = False

    def __post_init__(self) -> None:
        if (self.context < 0 or not 0 < self.full_interval < float("inf") or self.max_regions < 1
                or not 0 < self.max_area <= 1 or self.kernel < 1 or self.kernel % 2 == 0):
            raise ValueError("Bölgesel OCR ayarları geçersiz.")


@dataclass(frozen=True)
class Plan:
    regions: tuple[Rectangle, ...] | None
    reason: str
    compared_at: float = 0.0
    base_id: int | None = None
    shift: tuple[int, int] | None = None
    motion_ms: float = 0.0
    evidence: tuple[Rectangle, ...] = ()
    retry_frame: int | None = None
    plan_ms: float = 0.0


def pixel_changes(before: Image, after: Image) -> Image:
    unchanged = cv2.inRange(cv2.absdiff(before, after), (0, 0, 0), (0, 0, 0))
    return cv2.bitwise_not(unchanged)


def region_view(image: Image, box: Rectangle) -> Image:
    x, y, w, h = box
    return image[y:y + h, x:x + w]


def contains(outer: Rectangle, inner: Rectangle) -> bool:
    return intersection_area(outer, inner) == inner[2] * inner[3]


def translate(box: Rectangle, shift: tuple[int, int]) -> Rectangle:
    x, y, w, h = box
    dx, dy = shift
    return x + dx, y + dy, w, h


def scroll_preview(before: Image, masked: Image, after: Image, texts: tuple[OcrText, ...],
                   shift: tuple[int, int] | None = None, *, stationary_only: bool = False) -> Image | None:
    """Compose only from the masked reference. Current pixels can only validate copies."""
    stable = cv2.bitwise_not(pixel_changes(before, after))
    height, width = stable.shape
    fixed_count = cv2.countNonZero(stable)
    if fixed_count == width * height or stationary_only:
        return None
    min_resolved = width * height * .85
    shift = shift or motion_candidate(before, after, texts)
    if shift is None and fixed_count < min_resolved:
        shift = motion_candidate(before, after, texts, diagonal=True)
    if shift is None:
        return None
    dx, dy = shift
    target = max(0, dx), max(0, dy), width - abs(dx), height - abs(dy)
    source = translate(target, (-dx, -dy))
    moved = cv2.bitwise_not(pixel_changes(region_view(before, source), region_view(after, target)))
    resolved = stable.copy()
    updated = region_view(resolved, target)
    cv2.bitwise_or(updated, moved, dst=updated)
    if cv2.countNonZero(resolved) < min_resolved:
        return None
    # Each copied neighborhood must come from one alignment. A seam between
    # alignments must not join fragments into a newly readable value.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (33, 33))
    fixed_trusted = cv2.erode(stable, kernel)
    # Unresolved areas retain the last approved pixels until OCR finishes.
    preview = masked.copy()
    moved_pixels = region_view(masked, source)
    # In ambiguous pixels, preserve black masks from either reference position.
    fixed = region_view(fixed_trusted, target)
    visible = region_view(preview, target)
    cv2.bitwise_and(visible, moved_pixels, dst=visible, mask=cv2.bitwise_and(fixed, moved))
    trusted = cv2.erode(moved, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    # Respect stationary black masks even where their surroundings changed.
    same = region_view(stable, target)
    only_moved = cv2.bitwise_and(trusted, cv2.bitwise_not(fixed))
    cv2.copyTo(moved_pixels, only_moved, visible)
    cv2.bitwise_and(visible, region_view(masked, target), dst=visible, mask=cv2.bitwise_and(same, only_moved))
    preview.setflags(write=False)
    return preview


def translate_text(text: OcrText, shift: tuple[int, int]) -> OcrText:
    dx, dy = shift
    polygon = tuple((x + dx, y + dy) for x, y in text.polygon)
    words = (tuple(replace(word, bounds=translate(word.bounds, shift)) for word in text.words)
             if text.words is not None else None)
    return replace(text, polygon=polygon, bounds=translate(text.bounds, shift), words=words)


def verified_motion_hint(before: Image, after: Image, texts: tuple[OcrText, ...],
                         shift: tuple[int, int]) -> bool:
    """Try the prior approved displacement using independent, exact BGR anchors."""
    anchor = None
    size = before.shape[1::-1]
    for text in sorted(texts, key=lambda item: item.bounds[2]*item.bounds[3], reverse=True)[:8]:
        box = text.bounds
        target = translate(box, shift)
        if min(box[2:]) < 8 or clip(target, size) != target or (anchor and intersection_area(anchor, box)):
            continue
        pixels = region_view(before, box)
        if np.array_equal(pixels, region_view(after, target)) and np.any(pixels != pixels[0, 0]):
            if anchor is not None:
                return True
            anchor = box
    return False


def motion_candidate(before: Image, after: Image, texts: tuple[OcrText, ...], *,
                     diagonal: bool = False, vertical_limit: int | None = None) -> tuple[int, int] | None:
    """Find one displacement agreed on by distinct text patches."""
    size = before.shape[1::-1]
    width, height = size
    votes: dict[tuple[int, int], list[Rectangle]] = {}
    # ponytail: a bounded sample of whole-frame text anchors covers single-axis scrolling.
    for text in sorted(texts, key=lambda t: t.bounds[2] * t.bounds[3], reverse=True)[:8]:
        x, y, w, h = text.bounds
        pw, ph = min(w, 96), min(h, 28)
        if pw < 18 or ph < 8:
            continue
        x, y = x + (w - pw) // 2, y + (h - ph) // 2
        patch = region_view(before, (x, y, pw, ph))
        if patch.shape[:2] != (ph, pw) or not np.any(patch != patch[0, 0]):
            continue
        template = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        matches = set()
        axes = ((False, True),) if vertical_limit is not None else (
            ((True, True),) if diagonal else ((True, False), (False, True)))
        for horizontal, vertical in axes:
            rx = min(200, width // 3) if horizontal else 0
            ry = (min(200, height // 3) if vertical_limit is None else vertical_limit) if vertical else 0
            left, top = max(0, x - rx), max(0, y - ry)
            right, bottom = min(width, x + pw + rx), min(height, y + ph + ry)
            target = region_view(after, (left, top, right - left, bottom - top))
            scores = cv2.matchTemplate(cv2.cvtColor(target, cv2.COLOR_BGR2GRAY), template, cv2.TM_SQDIFF_NORMED)
            positions = np.argwhere(scores <= 1e-4)
            if len(positions) > 8:
                matches.clear()
                break
            for row, column in positions:
                a, b = left + int(column), top + int(row)
                if np.array_equal(patch, region_view(after, (a, b, pw, ph))):
                    matches.add((a - x, b - y))
        if len(matches) != 1 or (shift := matches.pop()) == (0, 0):
            continue
        anchors = votes.setdefault(shift, [])
        if not any(intersection_area(text.bounds, box) for box in anchors):
            anchors.append(text.bounds)
    if len(votes) == 1:
        shift, anchors = next(iter(votes.items()))
        if len(anchors) >= 2:
            return shift
    return None


def motion_input(before: Image, after: Image, texts: tuple[OcrText, ...],
                 shift: tuple[int, int]) -> tuple[Image, tuple[OcrText, ...]]:
    width, height = size = before.shape[1::-1]
    dx, dy = shift
    if not (bool(dx) != bool(dy) and abs(dx) < width and abs(dy) < height):
        raise ValueError("Geçersiz hareket ötelemesi.")
    overlap = (max(dx, 0), max(dy, 0), width - abs(dx), height - abs(dy))
    changes = np.full(after.shape[:2], 255, np.uint8)
    old = region_view(before, translate(overlap, (-dx, -dy)))
    region_view(changes, overlap)[:] = pixel_changes(old, region_view(after, overlap))
    translated = []
    for text in texts:
        box = translate(text.bounds, shift)
        visible = clip(box, size)
        if visible is None:
            continue
        x, y, w, h = text.bounds
        if visible != box or min(x, y, width - x - w, height - y - h) < 4:
            region_view(changes, visible)[:] = 255
        if visible == box:
            translated.append(translate_text(text, shift))
    return changes, tuple(translated)


def covered(changes: Image, regions: tuple[Rectangle, ...]) -> bool:
    for region in regions:
        region_view(changes, region)[:] = 0
    return cv2.countNonZero(changes) == 0


def choose_regions(changes: Image, texts: tuple[OcrText, ...], config: RegionalConfig) -> Plan:
    changed = cv2.countNonZero(changes)
    if not changed:
        return Plan((), "unchanged")
    if changed >= changes.size * config.max_area:
        return Plan(None, "large")
    height, width = changes.shape
    size = (width, height)
    kernel = np.ones((config.kernel, config.kernel), np.uint8)
    expanded = cv2.dilate(changes, kernel)
    contours, _ = cv2.findContours(expanded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Many tiny changes inside one video or widget need only one crop.
    # Keep the same context, whole-text expansion and final coverage checks.
    if len(contours) > 64:
        box = clip(cv2.boundingRect(expanded), size, config.context)
        if not box or box[2] * box[3] >= changes.size * config.max_area:
            return Plan(None, "many")
        regions = [box]
    else:
        regions = merge_boxes([box for item in contours if (box := clip(cv2.boundingRect(item), size, config.context))])

    # Absorb whole known OCR blocks touched by a crop, including their edges.
    remaining = [clip(text.bounds, size, 8) for text in texts]
    while remaining:
        touched = [box for box in remaining if box and any(intersection_area(box, region) for region in regions)]
        if not touched:
            break
        regions = merge_boxes(regions + touched)
        remaining = [box for box in remaining if box not in touched]

    if len(regions) > config.max_regions:
        return Plan(None, "many")
    if sum(w * h for _, _, w, h in regions) >= changes.size * config.max_area:
        return Plan(None, "large")
    if not regions or not covered(changes, tuple(regions)):
        return Plan(None, "coverage")
    return Plan(tuple(sorted(regions)), "regional")


def crosses_margin(text: Rectangle, region: Rectangle, size: tuple[int, int]) -> bool:
    x, y, w, h = text
    a, b, u, v = region
    return ((a > 0 and x - a < 4) or (b > 0 and y - b < 4)
            or (a + u < size[0] and a + u - x - w < 4)
            or (b + v < size[1] and b + v - y - h < 4))
