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


def motion_candidate(before: Image, after: Image, texts: tuple[OcrText, ...]) -> tuple[int, int] | None:
    """Find one axis-aligned displacement agreed on by distinct text patches."""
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
        for horizontal in (True, False):
            reach = min(200, (width if horizontal else height) // 3)
            left, top = (max(0, x - reach), y) if horizontal else (x, max(0, y - reach))
            right = min(width, x + pw + reach) if horizontal else x + pw
            bottom = y + ph if horizontal else min(height, y + ph + reach)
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
    contours, _ = cv2.findContours(cv2.dilate(changes, kernel), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Limit fragmentation before the pairwise merging pass.
    if len(contours) > 64:
        return Plan(None, "many")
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
