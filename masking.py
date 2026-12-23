from collections.abc import Sequence
from dataclasses import dataclass, field
from operator import index
from time import perf_counter
from typing import Literal

import cv2
import numpy as np

from change_detection import Rectangle
from config import SENSITIVE_DEFAULTS
from ocr import Image
from sensitive import INPUT_FIELD, SensitiveResult, clip, cover, intersection_area
from sensitive_rules import Category, Status
from visual_pii import CLASSES
from visual_yolo import SCREEN_YOLO_DEFAULTS, YOLO_CLASSES

DEFAULT_MASKED_STATUSES = frozenset({Status.VERIFIED, Status.CANDIDATE, Status.SUSPECTED})
MaskStyle = Literal["solid", "blur", "pixelate", "invisible"]
_ELLIPSE_KERNELS: dict[int, np.ndarray] = {}


@dataclass(frozen=True)
class MaskPolicy:
    statuses: frozenset[Status] = DEFAULT_MASKED_STATUSES
    padding: int = SENSITIVE_DEFAULTS.padding
    categories: frozenset[Category] = frozenset(Category)
    visual_categories: frozenset[str] = frozenset(CLASSES)
    yolo_categories: frozenset[str] = SCREEN_YOLO_DEFAULTS

    def __post_init__(self) -> None:
        if type(self.padding) is not int or self.padding < 0:
            raise ValueError("Maskeleme güvenlik payı sıfır veya pozitif tam sayı olmalı.")
        if not isinstance(self.statuses, frozenset) or not all(isinstance(item, Status) for item in self.statuses):
            raise ValueError("Maskeleme politikası geçersiz.")
        if not isinstance(self.categories, frozenset) or not all(isinstance(item, Category) for item in self.categories):
            raise ValueError("Maskeleme kategorileri geçersiz.")

        if not isinstance(self.visual_categories, frozenset) or not self.visual_categories.issubset(CLASSES):
            raise ValueError("Görsel maskeleme kategorileri geçersiz.")
        if not isinstance(self.yolo_categories, frozenset) or not self.yolo_categories.issubset(YOLO_CLASSES):
            raise ValueError("YOLO maskeleme kategorileri geçersiz.")

    def accepts(self, hit) -> bool:
        category = hit.category
        if hit.status not in self.statuses:
            return False
        if isinstance(category, Category):
            return category in self.categories
        if category.startswith("visual:"):
            return category.removeprefix("visual:") in self.visual_categories
        if category.startswith("yolo:"):
            return category.removeprefix("yolo:") in self.yolo_categories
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


def regularize_mask_boxes(boxes: Sequence[Rectangle], size: tuple[int, int]) -> list[Rectangle]:
    """Align column-grouped text mask boxes cleanly without ever shrinking any mask (fail-closed)."""
    n = len(boxes)
    if n < 2:
        return list(boxes)
    width, height = size
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    order = sorted(range(n), key=lambda idx: (boxes[idx][1], boxes[idx][0]))
    for pos, i in enumerate(order):
        xi, yi, wi, hi = boxes[i]
        for j in order[pos + 1:]:
            xj, yj, wj, hj = boxes[j]
            min_h, max_h = min(hi, hj), max(hi, hj)
            gap = yj - (yi + hi)
            if gap > max(140, 6 * max_h):
                break
            if gap < -min_h // 2:
                continue
            if max_h > 1.75 * min_h:
                continue
            if abs(xi - xj) > max(18, int(0.9 * min_h)):
                continue
            overlap_x = min(xi + wi, xj + wj) - max(xi, xj)
            if overlap_x < 0.45 * min(wi, wj):
                continue
            union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    result = list(boxes)
    for indices in groups.values():
        if len(indices) < 2:
            continue
        group_boxes = [boxes[i] for i in indices]
        col_left = min(x for x, _, _, _ in group_boxes)
        rights = [x + w for x, _, w, _ in group_boxes]
        widths = [w for _, _, w, _ in group_boxes]
        heights = [h for _, _, _, h in group_boxes]
        median_w = float(np.median(widths))
        median_h = float(np.median(heights))
        min_r, max_r = min(rights), max(rights)
        col_right = max_r if (max_r - min_r) <= max(56, int(0.32 * median_w)) else None
        min_h_g, max_h_g = min(heights), max(heights)
        target_h = max_h_g if (max_h_g - min_h_g) <= max(12, int(0.50 * median_h)) else None

        for i in indices:
            x, y, w, h = boxes[i]
            nx = max(0, min(x, col_left))
            nr = min(width, max(x + w, col_right) if col_right is not None else (x + w))
            if target_h is not None and target_h > h:
                cy = y + h / 2.0
                ny = max(0, min(y, int(round(cy - target_h / 2.0))))
                nb = min(height, max(y + h, ny + target_h))
                # Re-anchor top if bottom clipped at frame edge
                if nb - ny < target_h:
                    ny = max(0, min(y, nb - target_h))
            else:
                ny, nb = y, y + h
            result[i] = (nx, ny, nr - nx, nb - ny)
    return result


def mask_frame(image: Image, result: SensitiveResult, size: tuple[int, int],
               policy: MaskPolicy = MaskPolicy(), *, owned: bool = False) -> MaskResult:
    started = perf_counter()
    require_image(image, size)
    if result.ocr_failed:
        raise ValueError("Başarısız OCR sonucu maskelenemez.")

    text_boxes: list[Rectangle] = []
    other_boxes: list[Rectangle] = []
    for hit in result.findings:
        if hit.frame_id != result.frame_id or not isinstance(hit.status, Status):
            raise ValueError("Tespit kare kimliği veya durumu geçersiz.")
        if policy.accepts(hit):
            if any(source.needs_location for source in hit.sources):
                raise ValueError("Hassas değerin konumu doğrulanmadı.")
            regions = mask_regions(hit, size, policy)
            if isinstance(hit.category, Category) and hit.basis != INPUT_FIELD:
                text_boxes.extend(regions)
            else:
                other_boxes.extend(regions)

    boxes = regularize_mask_boxes(text_boxes, size) + other_boxes
    if owned and not (image.flags.owndata and image.flags.writeable):
        raise ValueError("Birleştirme tamponu yazılabilir ve bağımsız olmalı.")
    output = image if owned else image.copy()
    # Overlapping masks keep their exact union. The enclosing rectangle can
    # cover unrelated text in the empty corners between detections.
    for x, y, width, height in boxes:
        output[y:y + height, x:x + width] = 0
    count = len(merge_boxes(boxes)) if len(boxes) > 1 else len(boxes)
    return MaskResult(output, count, (perf_counter() - started) * 1000)


def require_mask(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    if (min(width, height) <= 0 or not isinstance(mask, np.ndarray)
            or mask.dtype != np.bool_ or mask.shape != (height, width)):
        raise ValueError("Piksel maskesi boyutu veya biçimi geçersiz.")
    return mask


def dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    if type(radius) is not int or radius < 0:
        raise ValueError("Maske genişletme yarıçapı sıfır veya pozitif tam sayı olmalı.")
    if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.ndim != 2:
        raise ValueError("Piksel maskesi 2B bool dizi olmalı.")
    if radius == 0:
        return mask.copy()
    kernel = _ELLIPSE_KERNELS.get(radius)
    if kernel is None:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        _ELLIPSE_KERNELS[radius] = kernel
    return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)


def boxes_to_mask(boxes: Sequence[Rectangle], size: tuple[int, int]) -> np.ndarray:
    width, height = size
    if min(width, height) <= 0:
        raise ValueError("Maske boyutu pozitif olmalı.")
    mask = np.zeros((height, width), dtype=bool)
    for box in boxes:
        x, y, w, h = require_box(box, size)
        mask[y:y + h, x:x + w] = True
    return mask


def compose_privacy_mask(
    mask_areas: Sequence[np.ndarray],
    *,
    allow_mask: np.ndarray | None = None,
    priority_areas: Sequence[np.ndarray] = (),
    size: tuple[int, int],
) -> np.ndarray:
    width, height = size
    if min(width, height) <= 0:
        raise ValueError("Maske boyutu pozitif olmalı.")
    base = np.zeros((height, width), dtype=bool)
    for area in mask_areas:
        base |= require_mask(area, size)
    if allow_mask is not None:
        base &= ~require_mask(allow_mask, size)
    for area in priority_areas:
        base |= require_mask(area, size)
    return base


def _pixelate_roi(roi: Image, pixel_size: int) -> Image:
    height, width = roi.shape[:2]
    small_w = max(1, width // pixel_size)
    small_h = max(1, height // pixel_size)
    small = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)


def _fast_blur_roi(roi: Image, blur_ksize: int) -> Image:
    height, width = roi.shape[:2]
    if blur_ksize >= 15 and min(height, width) >= 64:
        small_w = max(16, width // 4)
        small_h = max(16, height // 4)
        small_k = max(3, (blur_ksize // 4) | 1)
        small = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_AREA)
        blurred = cv2.GaussianBlur(small, (small_k, small_k), 0)
        return cv2.resize(blurred, (width, height), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(roi, (blur_ksize, blur_ksize), 0)


def _inpaint_downscaled(
    src: Image,
    known_bg: np.ndarray,
    *,
    inpaint_scale: float = 0.25,
    max_inpaint_dim: int = 192,
    inpaint_radius: float = 3.0,
) -> Image:
    """Fast masked-normalized downscaled Telea inpainting with zero foreground bleed."""
    height, width = src.shape[:2]
    if not np.any(known_bg):
        return np.zeros((height, width, 3), dtype=np.uint8)
    scale = min(inpaint_scale, max_inpaint_dim / max(width, height))
    small_w = max(8, min(width, round(width * scale)))
    small_h = max(8, min(height, round(height * scale)))

    known_f = known_bg.astype(np.float32)
    weighted = src.astype(np.float32) * known_f[:, :, None]
    small_num = cv2.resize(weighted, (small_w, small_h), interpolation=cv2.INTER_AREA)
    small_den = cv2.resize(known_f, (small_w, small_h), interpolation=cv2.INTER_AREA)
    small_src = np.clip(np.rint(small_num / np.maximum(small_den[:, :, None], 1e-4)), 0, 255).astype(np.uint8)

    small_mask = (small_den < 0.5).astype(np.uint8) * 255
    if not np.any(small_mask):
        small_mask = (small_den <= 1e-4).astype(np.uint8) * 255
    if np.any(small_mask):
        if np.all(small_mask > 0):
            return np.zeros((height, width, 3), dtype=np.uint8)
        inpainted_small = cv2.inpaint(small_src, small_mask, float(inpaint_radius), cv2.INPAINT_TELEA)
    else:
        inpainted_small = small_src
    return cv2.resize(inpainted_small, (width, height), interpolation=cv2.INTER_LINEAR)


class CleanPlateBackground:
    """Ghost-free EMA room background model with downscaled Telea inpainting fallback."""

    def __init__(
        self,
        size: tuple[int, int],
        *,
        ema_alpha: float = 0.05,
        inpaint_scale: float = 0.25,
        max_inpaint_dim: int = 192,
        inpaint_radius: float = 3.0,
    ) -> None:
        width, height = size
        if min(width, height) <= 0:
            raise ValueError("Temiz arka plan boyutu pozitif olmalı.")
        if not (0.0 < ema_alpha <= 1.0):
            raise ValueError("ema_alpha (0, 1] aralığında olmalı.")
        if not (0.0 < inpaint_scale <= 1.0):
            raise ValueError("inpaint_scale (0, 1] aralığında olmalı.")
        if max_inpaint_dim < 16 or inpaint_radius <= 0.0:
            raise ValueError("Inpainting parametreleri geçersiz.")
        self.size = (int(width), int(height))
        self.ema_alpha = float(ema_alpha)
        self.inpaint_scale = float(inpaint_scale)
        self.max_inpaint_dim = int(max_inpaint_dim)
        self.inpaint_radius = float(inpaint_radius)
        self._plate = np.zeros((height, width, 3), dtype=np.float32)
        self._observed = np.zeros((height, width), dtype=bool)

    @property
    def coverage(self) -> float:
        return float(np.count_nonzero(self._observed)) / float(self._observed.size)

    def reset(self) -> None:
        self._plate.fill(0.0)
        self._observed.fill(False)

    def update(self, image: Image, occupied_mask: np.ndarray) -> None:
        require_image(image, self.size)
        require_mask(occupied_mask, self.size)
        clear = ~occupied_mask
        if not np.any(clear):
            return
        img_f32 = image.astype(np.float32)
        first_time = clear & ~self._observed
        if np.any(first_time):
            self._plate[first_time] = img_f32[first_time]
        repeat = clear & self._observed
        if np.any(repeat):
            a = self.ema_alpha
            self._plate[repeat] = (1.0 - a) * self._plate[repeat] + a * img_f32[repeat]
        self._observed |= clear

    def render_background(
        self,
        image: Image,
        target_mask: np.ndarray,
        *,
        occupied_mask: np.ndarray | None = None,
    ) -> Image:
        require_image(image, self.size)
        require_mask(target_mask, self.size)
        bg = np.clip(np.rint(self._plate), 0, 255).astype(np.uint8)
        unseen = target_mask & ~self._observed
        if not np.any(unseen):
            return bg
        occ = occupied_mask if occupied_mask is not None else target_mask
        require_mask(occ, self.size)
        known_bg = self._observed | (~occ)
        if not np.any(known_bg):
            bg[unseen] = 0
            return bg
        src = bg.copy()
        fresh_clear = (~self._observed) & (~occ)
        if np.any(fresh_clear):
            src[fresh_clear] = image[fresh_clear]
        inpainted = _inpaint_downscaled(
            src,
            known_bg,
            inpaint_scale=self.inpaint_scale,
            max_inpaint_dim=self.max_inpaint_dim,
            inpaint_radius=self.inpaint_radius,
        )
        bg[unseen] = inpainted[unseen]
        return bg


def apply_pixel_mask(
    image: Image,
    mask: np.ndarray,
    *,
    style: MaskStyle = "blur",
    dilation: int = 0,
    feather: int = 0,
    blur_ksize: int = 31,
    pixel_size: int = 16,
    background: Image | None = None,
    owned: bool = False,
    readonly: bool = True,
) -> Image:
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Kare boyutu veya biçimi geçersiz.")
    height, width = image.shape[:2]
    size = (width, height)
    require_image(image, size)
    require_mask(mask, size)
    if style not in ("solid", "blur", "pixelate", "invisible"):
        raise ValueError("Maske stili geçersiz.")
    if background is not None:
        require_image(background, size)
    if type(dilation) is not int or dilation < 0:
        raise ValueError("Maske genişletme yarıçapı negatif olamaz.")
    if type(feather) is not int or feather < 0:
        raise ValueError("Maske yumuşatma yarıçapı negatif olamaz.")
    if type(blur_ksize) is not int or blur_ksize < 3 or blur_ksize % 2 == 0:
        raise ValueError("Bulanıklaştırma çekirdeği en az 3 ve tek tam sayı olmalı.")
    if type(pixel_size) is not int or pixel_size < 2:
        raise ValueError("Pikselleştirme boyutu en az 2 olmalı.")
    if owned and not (image.flags.owndata and image.flags.writeable):
        raise ValueError("Birleştirme tamponu yazılabilir ve bağımsız olmalı.")

    output = image if owned else image.copy()
    effective = dilate_mask(mask, dilation)
    rows, cols = np.nonzero(effective)
    if rows.size == 0:
        if readonly:
            output.setflags(write=False)
        return output

    if style == "solid":
        margin = 0
    elif style == "invisible":
        margin = feather * 2 + 1
    else:
        margin = max(blur_ksize // 2, feather * 2 + 1)
    x0 = max(0, int(cols.min()) - margin)
    y0 = max(0, int(rows.min()) - margin)
    x1 = min(width, int(cols.max()) + 1 + margin)
    y1 = min(height, int(rows.max()) + 1 + margin)

    roi_out = output[y0:y1, x0:x1]
    roi_mask = effective[y0:y1, x0:x1]

    if style == "solid":
        roi_out[roi_mask] = 0
    else:
        if style == "blur":
            obscured = _fast_blur_roi(roi_out, blur_ksize)
        elif style == "pixelate":
            obscured = _pixelate_roi(roi_out, pixel_size)
        else:
            if background is not None:
                obscured = background[y0:y1, x0:x1]
            else:
                obscured = _inpaint_downscaled(image, ~effective)[y0:y1, x0:x1]
        if feather > 0:
            fk = 2 * feather + 1
            alpha = cv2.GaussianBlur(roi_mask.astype(np.float32), (fk, fk), 0)
            # Fail-closed outward-only feathering: every core masked pixel stays 100% obscured.
            alpha = np.maximum(alpha, roi_mask.astype(np.float32))[:, :, None]
            blended = np.rint(roi_out.astype(np.float32) * (1.0 - alpha) + obscured.astype(np.float32) * alpha)
            roi_out[:] = np.clip(blended, 0, 255).astype(np.uint8)
        else:
            roi_out[roi_mask] = obscured[roi_mask]

    if readonly:
        output.setflags(write=False)
    return output
