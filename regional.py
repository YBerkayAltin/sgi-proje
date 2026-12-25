from dataclasses import dataclass, replace

import cv2
import numpy as np

from change_detection import Rectangle
from masking import merge_boxes
from ocr import Image, OcrText
from sensitive import clip, cover, intersection_area


@dataclass(frozen=True)
class RegionalConfig:
    context: int = 32
    full_interval: float = 30.0
    max_regions: int = 8
    max_area: float = 0.50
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
    cv2.bitwise_not(unchanged, dst=unchanged)
    return unchanged


def pixel_changes_in_regions(before: Image, after: Image,
                             dirty_rects: tuple[Rectangle, ...] | None = None) -> Image:
    """Diff only inside DXGI dirty rects when they cover a strict subset of the frame."""
    if not dirty_rects:
        return pixel_changes(before, after)
    height, width = before.shape[:2]
    total_area = width * height
    if total_area <= 0:
        return pixel_changes(before, after)
    valid: list[Rectangle] = []
    dirty_area = 0
    for box in dirty_rects:
        clipped = clip(box, (width, height))
        if clipped is not None:
            valid.append(clipped)
            dirty_area += clipped[2] * clipped[3]
    if not valid or dirty_area * 10 >= total_area * 6:
        return pixel_changes(before, after)
    mask = np.zeros((height, width), dtype=np.uint8)
    for x, y, w, h in valid:
        sub = pixel_changes(before[y:y + h, x:x + w], after[y:y + h, x:x + w])
        cv2.bitwise_or(mask[y:y + h, x:x + w], sub, dst=mask[y:y + h, x:x + w])
    return mask


def region_view(image: Image, box: Rectangle) -> Image:
    x, y, w, h = box
    return image[y:y + h, x:x + w]


def contains(outer: Rectangle, inner: Rectangle) -> bool:
    return intersection_area(outer, inner) == inner[2] * inner[3]


def translate(box: Rectangle, shift: tuple[int, int]) -> Rectangle:
    x, y, w, h = box
    dx, dy = shift
    return x + dx, y + dy, w, h


def _find_scroll_viewport(before: Image, stable: Image, moved: Image, target: Rectangle,
                          shift: tuple[int, int]) -> Rectangle | None:
    """Locate the scrolling viewport rectangle as the union of where moving content
    started (`before`) and landed (`after`), stopping cleanly at stationary chrome edges."""
    height, width = stable.shape
    tx, ty, tw, th = target
    dx, dy = shift
    excl_moved = np.zeros((height, width), dtype=np.uint8)
    excl_fixed = np.zeros((height, width), dtype=np.uint8)
    st_t = region_view(stable, target)
    excl_moved[ty:ty + th, tx:tx + tw] = (moved != 0) & (st_t == 0)
    excl_fixed[ty:ty + th, tx:tx + tw] = (st_t != 0) & (moved == 0)
    if ty > 0:
        excl_fixed[:ty, :] = stable[:ty, :] != 0
    if ty + th < height:
        excl_fixed[ty + th:, :] = stable[ty + th:, :] != 0
    if tx > 0:
        excl_fixed[:, :tx] = stable[:, :tx] != 0
    if tx + tw < width:
        excl_fixed[:, tx + tw:] = stable[:, tx + tw:] != 0

    row_moved = np.count_nonzero(excl_moved, axis=1)
    row_fixed = np.count_nonzero(excl_fixed, axis=1)
    m_rows = np.flatnonzero((row_moved >= 8) & (row_moved >= row_fixed))
    if not m_rows.size:
        return None
    # Every moving pixel existed at `p - shift` in `before` and `p` in `after`,
    # so the viewport must span the union of both ranges (covering newly-revealed strips).
    vy0 = max(0, min(int(m_rows[0]), int(m_rows[0]) - dy))
    vy1 = min(height, max(int(m_rows[-1]), int(m_rows[-1]) - dy) + 1)

    col_moved = np.count_nonzero(excl_moved[int(m_rows[0]):int(m_rows[-1]) + 1, :], axis=0)
    col_fixed = np.count_nonzero(excl_fixed[int(m_rows[0]):int(m_rows[-1]) + 1, :], axis=0)
    m_cols = np.flatnonzero((col_moved >= 4) & (col_moved >= col_fixed))
    if not m_cols.size:
        return None
    vx0 = max(0, min(int(m_cols[0]), int(m_cols[0]) - dx))
    vx1 = min(width, max(int(m_cols[-1]), int(m_cols[-1]) - dx) + 1)

    # Distinguish real stationary chrome (tabs, sidebars, taskbars) from uniform background
    # by checking direct 1px intensity boundaries/edges in `before`.
    gray0 = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY).astype(np.int16)
    edges0 = np.zeros_like(stable, dtype=np.uint8)
    dy_edge = (np.abs(gray0[1:, :] - gray0[:-1, :]) >= 4).astype(np.uint8)
    dx_edge = (np.abs(gray0[:, 1:] - gray0[:, :-1]) >= 4).astype(np.uint8)
    edges0[1:, :] |= dy_edge
    edges0[:-1, :] |= dy_edge
    edges0[:, 1:] |= dx_edge
    edges0[:, :-1] |= dx_edge
    fixed_edges = (excl_fixed != 0) & (edges0 != 0)

    col_fe = np.count_nonzero(fixed_edges[vy0:vy1, :], axis=0)
    col_edge_stop = max(8, (vy1 - vy0) // 24)
    while vx0 > 0 and col_fe[vx0 - 1] < col_edge_stop:
        vx0 -= 1
    while vx1 < width and col_fe[vx1] < col_edge_stop:
        vx1 += 1

    row_fe = np.count_nonzero(fixed_edges[:, vx0:vx1], axis=1)
    row_edge_stop = max(16, (vx1 - vx0) // 12)
    steps = 0
    while vy0 > 0 and steps < 64 and row_fe[vy0 - 1] < row_edge_stop:
        vy0 -= 1
        steps += 1
    steps = 0
    while vy1 < height and steps < 64 and row_fe[vy1] < row_edge_stop:
        vy1 += 1
        steps += 1

    if vx1 - vx0 < 24 or vy1 - vy0 < 24:
        return None
    return (vx0, vy0, vx1 - vx0, vy1 - vy0)


def _viewport_bg_color(masked_vp: Image) -> np.ndarray:
    """Sample a neutral opaque fill colour from the viewport, ignoring pure-black mask boxes."""
    sample = masked_vp[::4, ::4].reshape(-1, 3)
    if not sample.size:
        return np.zeros(3, dtype=np.uint8)
    non_black = sample[np.any(sample > 4, axis=1)]
    pool = non_black if non_black.size else sample
    return np.median(pool, axis=0).astype(np.uint8)


def scroll_preview(before: Image, masked: Image, after: Image, texts: tuple[OcrText, ...],
                   shift: tuple[int, int] | None = None, *, stationary_only: bool = False) -> Image | None:
    """Compose only from the masked reference. Current pixels can only validate copies."""
    stable = cv2.bitwise_not(pixel_changes(before, after))
    height, width = stable.shape
    fixed_count = cv2.countNonZero(stable)
    if fixed_count == width * height or stationary_only:
        return None
    min_resolved = width * height * .62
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
    # Never apply un-eroded pixel-change masks (`moved` or `stable`) directly to
    # output pixels: doing so can carve a readable glyph stencil of incoming text
    # into an overlapping black mask box.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    fixed_trusted = cv2.erode(stable, kernel)
    preview = masked.copy()

    viewport = _find_scroll_viewport(before, stable, moved, target, shift)
    if viewport is not None:
        vx, vy, vw, vh = viewport
        # Avoid flashing a giant blank void on huge page-jump scrolls; wait for OCR instead.
        if abs(dy) > vh * 0.35 or abs(dx) > vw * 0.35:
            return None
        # 1. Isolate genuinely stationary floating overlays inside the viewport
        #    (e.g., position:fixed widgets/buttons) BEFORE shifting `masked`, so they
        #    are erased from the shifted copy and never duplicated into moving content.
        moved_full = np.zeros((height, width), dtype=np.uint8)
        region_view(moved_full, target)[:] = moved
        moved_dilated = cv2.dilate(moved_full, kernel)
        vp_stable = stable[vy:vy + vh, vx:vx + vw]
        vp_moved_dil = moved_dilated[vy:vy + vh, vx:vx + vw]
        overlay_mask = cv2.bitwise_and(
            fixed_trusted[vy:vy + vh, vx:vx + vw],
            cv2.bitwise_not(vp_moved_dil),
        )
        bg_color = _viewport_bg_color(masked[vy:vy + vh, vx:vx + vw])
        source_vp = masked[vy:vy + vh, vx:vx + vw].copy()
        has_overlay = cv2.countNonZero(overlay_mask) > 0
        if has_overlay:
            erase_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17))
            overlay_erase = cv2.bitwise_and(cv2.dilate(overlay_mask, erase_kernel), vp_stable)
            source_vp[overlay_erase != 0] = bg_color
        # 2. Clear the scrolling viewport to a clean opaque background so newly-revealed
        #    unscanned strips never duplicate old rows from `masked`.
        preview[vy:vy + vh, vx:vx + vw] = bg_color
        # 3. Copy the valid shifted rectangle solidly from `source_vp` (already 100% redacted
        #    and stripped of stationary floating widgets), eliminating ghost duplicates.
        tx0 = max(vx, vx + dx)
        ty0 = max(vy, vy + dy)
        tx1 = min(vx + vw, vx + vw + dx)
        ty1 = min(vy + vh, vy + vh + dy)
        if tx1 > tx0 and ty1 > ty0:
            sx0, sy0 = tx0 - dx - vx, ty0 - dy - vy
            sx1, sy1 = tx1 - dx - vx, ty1 - dy - vy
            preview[ty0:ty1, tx0:tx1] = source_vp[sy0:sy1, sx0:sx1]
        # 4. Restore stationary floating overlays ONCE at their true stationary position.
        if has_overlay:
            overlay_restore = cv2.bitwise_and(
                cv2.dilate(overlay_mask, kernel),
                cv2.bitwise_not(vp_moved_dil),
            )
            cv2.copyTo(masked[vy:vy + vh, vx:vx + vw], overlay_restore, preview[vy:vy + vh, vx:vx + vw])
        preview.setflags(write=False)
        return preview

    # Fallback when no contiguous scrolling viewport is isolated: safe eroded copy.
    moved_pixels = region_view(masked, source)
    fixed = region_view(fixed_trusted, target)
    visible = region_view(preview, target)
    trusted = cv2.erode(moved, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    cv2.bitwise_and(visible, moved_pixels, dst=visible, mask=cv2.bitwise_and(fixed, trusted))
    only_moved = cv2.bitwise_and(trusted, cv2.bitwise_not(fixed))
    cv2.copyTo(moved_pixels, only_moved, visible)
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
    for text in sorted(texts, key=lambda item: item.bounds[2]*item.bounds[3], reverse=True)[:12]:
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
    after_gray = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)
    # Sample enough distinct text anchors so stationary browser chrome does not starve scrolling blocks.
    for text in sorted(texts, key=lambda t: t.bounds[2] * t.bounds[3], reverse=True)[:18]:
        x, y, w, h = text.bounds
        pw, ph = min(w, 96), min(h, 28)
        if pw < 18 or ph < 8:
            continue
        x, y = x + (w - pw) // 2, y + (h - ph) // 2
        patch = region_view(before, (x, y, pw, ph))
        if patch.shape[:2] != (ph, pw) or not np.any(patch != patch[0, 0]):
            continue
        # Skip stationary UI chrome immediately without running template matching.
        if np.array_equal(patch, region_view(after, (x, y, pw, ph))):
            continue
        template = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        use_coarse = pw >= 24 and ph >= 12
        tmpl_small = template[::2, ::2] if use_coarse else None
        matches = set()
        axes = ((False, True),) if vertical_limit is not None else (
            ((True, True),) if diagonal else ((False, True), (True, False)))
        for horizontal, vertical in axes:
            rx = min(200, width // 3) if horizontal else 0
            ry = (min(200 if diagonal else 420, height // (3 if diagonal else 2))
                  if vertical_limit is None else vertical_limit) if vertical else 0
            left, top = max(0, x - rx), max(0, y - ry)
            right, bottom = min(width, x + pw + rx), min(height, y + ph + ry)
            target_gray = after_gray[top:bottom, left:right]
            if use_coarse and tmpl_small is not None and (right - left) >= pw + 8 and (bottom - top) >= ph + 8:
                coarse_target = target_gray[::2, ::2]
                if coarse_target.shape[0] >= tmpl_small.shape[0] and coarse_target.shape[1] >= tmpl_small.shape[1]:
                    c_scores = cv2.matchTemplate(coarse_target, tmpl_small, cv2.TM_SQDIFF_NORMED)
                    c_pos = np.argwhere(c_scores <= 0.02)
                    if len(c_pos) > 24:
                        matches.clear()
                        break
                    for crow, ccol in c_pos:
                        r0 = max(0, int(crow) * 2 - 2)
                        c0 = max(0, int(ccol) * 2 - 2)
                        r1 = min(bottom - top - ph + 1, int(crow) * 2 + 3)
                        c1 = min(right - left - pw + 1, int(ccol) * 2 + 3)
                        for row in range(r0, r1):
                            for col in range(c0, c1):
                                a, b = left + col, top + row
                                if np.array_equal(patch, region_view(after, (a, b, pw, ph))):
                                    matches.add((a - x, b - y))
                    continue
            scores = cv2.matchTemplate(target_gray, template, cv2.TM_SQDIFF_NORMED)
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
            # Early exit once a single displacement has strong multi-anchor consensus.
            if len(votes) == 1 and len(anchors) >= 4:
                return shift
    if not votes:
        return None
    ranked = sorted(votes.items(), key=lambda item: len(item[1]), reverse=True)
    top_shift, top_anchors = ranked[0]
    if len(ranked) == 1 and len(top_anchors) >= 2:
        return top_shift
    if len(ranked) >= 2 and len(top_anchors) >= 3 and len(top_anchors) >= 2 * len(ranked[1][1]):
        return top_shift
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
    # Preserve genuinely stationary chrome (browser tabs, address bar, taskbar, fixed widgets)
    # whose entire 9x9 neighborhood is pixel-identical between `before` and `after`, so motion
    # OCR scans only the newly-revealed scroll strip instead of falling back to full-frame OCR.
    # Inside `overlap`, clearing `stationary_safe` only removes collisions between moving content
    # and fixed chrome. Outside `overlap` (the newly-revealed edge strip), only clear connected
    # stationary components that contain real UI structure (non-uniform pixels), so an empty
    # newly-revealed background strip still triggers a clean motion plan.
    stationary = cv2.bitwise_not(pixel_changes(before, after))
    chrome_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    stationary_safe = cv2.erode(stationary, chrome_kernel, borderType=cv2.BORDER_REPLICATE)
    ov_changes = region_view(changes, overlap)
    ov_changes[region_view(stationary_safe, overlap) != 0] = 0
    edge_mask = np.ones(after.shape[:2], dtype=np.uint8)
    region_view(edge_mask, overlap)[:] = 0
    edge_stat = cv2.bitwise_and(stationary_safe, edge_mask * 255)
    if cv2.countNonZero(edge_stat):
        edge_pixels = before[edge_stat != 0]
        if edge_pixels.size and np.any(edge_pixels != edge_pixels[0]):
            changes[edge_stat != 0] = 0
    translated = []
    for text in texts:
        # Retain stationary OCR blocks inside pixel-identical UI chrome verbatim.
        if (np.all(region_view(stationary_safe, text.bounds) != 0)
                and np.array_equal(region_view(before, text.bounds), region_view(after, text.bounds))):
            translated.append(text)
            continue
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
