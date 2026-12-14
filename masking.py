from dataclasses import dataclass, field
from operator import index
from time import perf_counter

import numpy as np

from change_detection import Rectangle
from config import SENSITIVE_DEFAULTS
from ocr import Image
from sensitive import INPUT_FIELD, SensitiveResult, clip, cover, intersection_area
from sensitive_rules import Category, Status
from visual_pii import CLASSES

DEFAULT_MASKED_STATUSES = frozenset({Status.VERIFIED, Status.CANDIDATE, Status.SUSPECTED})


@dataclass(frozen=True)
class MaskPolicy:
    statuses: frozenset[Status] = DEFAULT_MASKED_STATUSES
    padding: int = SENSITIVE_DEFAULTS.padding
    categories: frozenset[Category] = frozenset(Category)
    visual_categories: frozenset[str] = frozenset(CLASSES)

    def __post_init__(self) -> None:
        if type(self.padding) is not int or self.padding < 0:
            raise ValueError("Maskeleme güvenlik payı sıfır veya pozitif tam sayı olmalı.")
        if not isinstance(self.statuses, frozenset) or not all(isinstance(item, Status) for item in self.statuses):
            raise ValueError("Maskeleme politikası geçersiz.")
        if not isinstance(self.categories, frozenset) or not all(isinstance(item, Category) for item in self.categories):
            raise ValueError("Maskeleme kategorileri geçersiz.")

        if not isinstance(self.visual_categories, frozenset) or not self.visual_categories.issubset(CLASSES):
            raise ValueError("Görsel maskeleme kategorileri geçersiz.")

    def accepts(self, hit) -> bool:
        category = hit.category
        if hit.status not in self.statuses:
            return False
        if isinstance(category, Category):
            return category in self.categories
        if category.startswith("visual:"):
            return category.removeprefix("visual:") in self.visual_categories
        return True


@dataclass(frozen=True)
class MaskResult:
    image: Image = field(repr=False, compare=False)
    count: int
    elapsed_ms: float


def require_image(image: Image, size: tuple[int, int]) -> None:
    width, height = size
    if (min(width, height) <= 0 or not isinstance(image, np.ndarray)
            or image.dtype != np.uint8 or image.shape != (height, width, 3)):
        raise ValueError("Kare boyutu veya biçimi geçersiz.")


def require_box(bounds: Rectangle, size: tuple[int, int]) -> Rectangle:
    if any(isinstance(value, (bool, np.bool_)) for value in bounds):
        raise ValueError("Maske kutusu koordinatları tam sayı olmalı.")
    x, y, w, h = map(index, bounds)
    box = clip((x, y, w, h), size)
    if min(w, h) <= 0 or box is None:
        raise ValueError("Maske kutusu görüntüyü kapsamıyor.")
    return box


def merge_boxes(boxes: list[Rectangle]) -> list[Rectangle]:
    merged: list[Rectangle] = []
    for box in boxes:
        pos = 0
        while pos < len(merged):
            if intersection_area(box, merged[pos]):
                box = cover((box, merged.pop(pos)))
                pos = 0
            else:
                pos += 1
        merged.append(box)
    return merged


def mask_bounds(hit, size, policy):
    padding = 0 if hit.basis == INPUT_FIELD else policy.padding
    box = cover([require_box(hit.source_bounds, size),
                 *(require_box(source.bounds, size) for source in hit.sources)])
    return clip(box, size, padding)


def mask_regions(hit, size, policy):
    if any(source.block.words is not None or source.value_box is not None for source in hit.sources):
        return tuple(require_box(source.bounds, size) for source in hit.sources)
    return (mask_bounds(hit, size, policy),)


def mask_frame(image: Image, result: SensitiveResult, size: tuple[int, int],
               policy: MaskPolicy = MaskPolicy(), *, owned: bool = False) -> MaskResult:
    started = perf_counter()
    require_image(image, size)
    if result.ocr_failed:
        raise ValueError("Başarısız OCR sonucu maskelenemez.")

    boxes = []
    for hit in result.findings:
        if hit.frame_id != result.frame_id or not isinstance(hit.status, Status):
            raise ValueError("Tespit kare kimliği veya durumu geçersiz.")
        if policy.accepts(hit):
            if any(source.needs_location for source in hit.sources):
                raise ValueError("Hassas değerin konumu doğrulanmadı.")
            boxes.extend(mask_regions(hit, size, policy))

    if owned and not (image.flags.owndata and image.flags.writeable):
        raise ValueError("Birleştirme tamponu yazılabilir ve bağımsız olmalı.")
    output = image if owned else image.copy()
    # Overlapping masks keep their exact union. The enclosing rectangle can
    # cover unrelated text in the empty corners between detections.
    for x, y, width, height in boxes:
        output[y:y + height, x:x + width] = 0
    count = len(merge_boxes(boxes)) if len(boxes) > 1 else len(boxes)
    return MaskResult(output, count, (perf_counter() - started) * 1000)
