"""Pure geometric and pixel-level coverage verification helpers for SafeFrameManager."""
from dataclasses import replace
import re

import cv2
import numpy as np

from change_detection import Rectangle
from masking import mask_regions
from ocr import Image
from ocr_worker import Scan
from regional import Plan, contains, region_view, translate
from sensitive import SensitiveFinding, SourceSpan, clip, cover, geometric_finding, intersection_area
from sensitive_rules import Category, Status, valid_iban
from smart_fields import LABELS, field_interior

# These are column labels in a bank-account table, not stand-alone names.
_BANK_ROW_LABEL = re.compile(r"(?:[^\W\d_]+(?:\s+[^\W\d_]+)*\s+bankas[ıi]|[^\W\d_]{2,}bank)", re.I)
_ACCOUNT_HEADING = re.compile(r"(?:türk liras[ıi]|döviz)\s+hesap bilgileri", re.I)
_CURRENCY_LABELS = frozenset({"TRY", "USD", "EUR", "GBP", "CHF", "JPY", "CAD", "AUD", "CNY", "SAR"})
_PARTIAL_IBAN = re.compile(r"TR[0-9]{2}(?:[ \t]+[A-Z0-9]{4}){4,5}(?:[ \t]+[A-Z0-9]{1,3})?")
_PARTIAL_IBAN_BASIS = "verified IBAN column"
_PROSE_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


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


def _same_rechecked_iban(prior, current):
    return (prior.value == current.value or (prior.basis == _PARTIAL_IBAN_BASIS
            and (current.value.startswith(prior.value) or
                 (current.basis == _PARTIAL_IBAN_BASIS and prior.value.startswith(current.value)))))


def _public_bank_labels(texts, findings):
    ibans = [hit.source_bounds for hit in findings if hit.category == Category.IBAN and valid_iban(hit.value)]
    if len(ibans) < 2:
        return ()
    public = []
    for text in texts:
        if text.confidence < .85:
            continue
        value = " ".join(text.text.split())
        x, y, width, height = text.bounds
        if _BANK_ROW_LABEL.fullmatch(value) or value in _CURRENCY_LABELS:
            match = any(x + width < left
                        and min(y + height, top + h) - max(y, top) >= .6 * min(height, h)
                        for left, top, _, h in ibans)
        elif _ACCOUNT_HEADING.fullmatch(value):
            match = any(x + width < left and 0 <= top - y <= 6 * height for left, top, _, _ in ibans)
        else:
            continue
        if match:
            public.append(text.bounds)
    return tuple(public)


_PARTIAL_IBAN = re.compile(r"TR[0-9]{2}(?:[ \t]+[A-Z0-9]{4}){3,5}(?:[ \t]+[A-Z0-9]{1,3})?")
_STANDALONE_OCCLUDED_IBAN = re.compile(r"TR[0-9]{2}(?:[ \t-]+[0-9]{4}){4,5}[ \t-]+[0-9]{1,3}")


def _partial_iban_rows(frame_id, texts, findings):
    verified = [hit for hit in findings if hit.category == Category.IBAN and valid_iban(hit.value)]
    partial = []
    for text in texts:
        raw = text.text.strip().upper()
        if text.confidence < .50:
            continue
        x, y, width, height = text.bounds
        if any(intersection_area(text.bounds, hit.source_bounds) for hit in verified):
            continue
        # 1. Corroborated IBAN column: expand mask to the full column width.
        if len(verified) >= 2 and _PARTIAL_IBAN.fullmatch(raw):
            value = "".join(raw.split())
            if len(value) < 26 and value[2:9].isdigit() and value[9] == "0":
                siblings = [hit for hit in verified if abs(hit.source_bounds[0] - x) <= max(16, height)
                            and height <= abs(hit.source_bounds[1] - y) <= 8 * height
                            and hit.source_bounds[2] <= 2 * width]
                if len({hit.value for hit in siblings}) >= 2:
                    right = max(x + width, *(hit.source_bounds[0] + hit.source_bounds[2] for hit in siblings))
                    bounds = (x, y, right - x, height)
                    span = SourceSpan(text, 0, len(text.text), value_box=bounds)
                    partial.append(SensitiveFinding(frame_id, Category.IBAN, Status.SUSPECTED, _PARTIAL_IBAN_BASIS,
                                                    text.text, value, (span,), (), text.confidence, bounds, bounds))
                    continue
        # 2. Standalone fail-closed protection when a floating icon/edge physically truncates
        #    a grouped Turkish IBAN mid-group (e.g. "TR87 0001 5001 5804 8000 97").
        if _STANDALONE_OCCLUDED_IBAN.fullmatch(raw):
            value = re.sub(r"[\s-]+", "", raw)
            if 18 <= len(value) < 26 and value[2:9].isdigit():
                bounds = (x, y, width, height)
                span = SourceSpan(text, 0, len(text.text), value_box=bounds)
                partial.append(SensitiveFinding(frame_id, Category.IBAN, Status.SUSPECTED, _PARTIAL_IBAN_BASIS,
                                                text.text, value, (span,), (), text.confidence, bounds, bounds))
    return tuple(partial)


def _iban_table_fragments(frame_id, texts, findings, size):
    """Mask interrupted OCR lines only inside a corroborated IBAN column."""
    verified = [hit for hit in findings if hit.category == Category.IBAN and valid_iban(hit.value)]
    fragments = []
    for text in texts:
        value = "".join(text.text.upper().split())
        if text.confidence < .40 or not value or not value.isascii():
            continue
        x, y, w, h = text.bounds
        column = [hit for hit in verified if abs(hit.source_bounds[0] - x) <= max(16, h)
                  and abs(hit.source_bounds[1] - y) <= 28 * max(h, hit.sources[0].block.bounds[3])
                  and 5 * hit.source_bounds[2] >= 3 * w]
        if len({hit.value for hit in column}) < 2:
            continue
        if any(intersection_area(text.bounds, span.bounds) >= .7 * w * h
               for hit in column for span in hit.sources):
            continue
        if any(hit.basis == _PARTIAL_IBAN_BASIS and any(span.block is text for span in hit.sources)
               for hit in findings):
            continue
        prefix = (text.confidence >= .40
                  and (re.fullmatch(r"TR[0-9A-Z]{12,23}", value)
                       or (not value.startswith("TR") and re.fullmatch(r"[A-Z]{2}[0-9]{2}[0-9A-Z]{10,28}", value)))
                  and sum(c.isdigit() for c in value) >= max(8, len(value) - 6))
        if text.confidence >= .90 and len(value) == 26 and re.fullmatch(r"TR[0-9A-Z]{24}", value):
            # A lone letter in an otherwise numeric account can be an OCR
            # substitution. Require both the verified column and a unique MOD-97 repair.
            letters = [i for i in range(2, len(value)) if value[i].isalpha()]
            if len(letters) == 1 and not valid_iban(value):
                i = letters[0]
                repairs = {candidate for digit in "0123456789"
                           if valid_iban(candidate := value[:i] + digit + value[i+1:])}
                if len(repairs) == 1:
                    value = repairs.pop()
                    prefix = True
        tail = False
        if text.confidence >= .60 and 1 <= len(value) <= 4 and re.fullmatch(r"[A-Z0-9]+", value) and any(c.isdigit() for c in value):
            # A short suffix belongs to an interrupted account row only when
            # aligned under its prefix or physically cut by the viewport.
            tail = (any(re.fullmatch(r"[A-Z]{2}[0-9]{2}[0-9A-Z]{10,24}", "".join(other.text.upper().split()))
                        and abs(other.bounds[0] - x) <= max(16, h)
                        and 0 < y - other.bounds[1] <= 2 * max(h, other.bounds[3])
                        and y >= other.bounds[1] + other.bounds[3] - 8 for other in texts)
                    or (re.fullmatch(r"[0-9OIL]+", value)
                        and (y <= max(8, h // 3) or y + h >= size[1] - 4)))
        if not (prefix or tail):
            continue
        bounds = clip(text.bounds, size, 3)
        if bounds is not None:
            span = SourceSpan(text, 0, len(text.text), value_box=bounds)
            fragments.append(SensitiveFinding(frame_id, Category.IBAN, Status.SUSPECTED, _PARTIAL_IBAN_BASIS,
                                              text.text, value, (span,), (), text.confidence, bounds, bounds))
    return tuple(fragments)


def _iban_viewport_edges(frame_id, findings, image, texts=()):
    """Cover clipped glyphs missed entirely by OCR in a verified account column."""
    size = image.shape[1::-1]
    verified = [hit for hit in findings if hit.category == Category.IBAN and valid_iban(hit.value)
                and hit.source_bounds[2] >= 5 * hit.sources[0].block.bounds[3]]
    if len({hit.value for hit in verified}) < 2:
        return ()
    x0 = min(hit.source_bounds[0] for hit in verified)
    if max(hit.source_bounds[0] for hit in verified) - x0 > 14:
        return ()
    right = max(hit.source_bounds[0] + hit.source_bounds[2] for hit in verified)
    line_height = int(np.median([span.block.bounds[3] for hit in verified for span in hit.sources]))
    edge = min(22, max(8, line_height))
    left = max(0, x0 - 5)
    right = min(size[0], right + min(28, line_height))

    # Reference background color & chroma from verified IBAN rows so browser chrome,
    # address bars, bookmark bars (colorful favicons), and footers are never mistaken
    # for clipped IBAN rows.
    ref_bgs = []
    ref_chromas = []
    for hit in verified:
        area = region_view(image, hit.source_bounds)
        if area.size:
            ref_bgs.append(np.median(area.reshape(-1, 3), axis=0))
            ch = area.max(axis=2).astype(np.int16) - area.min(axis=2).astype(np.int16)
            ref_chromas.append(int(np.percentile(ch, 98)))
    ref_bg = np.median(ref_bgs, axis=0) if ref_bgs else None
    ref_monochrome = bool(ref_chromas) and max(ref_chromas) < 35

    ys = sorted(hit.source_bounds[1] for hit in verified)
    gaps = [b - a for a, b in zip(ys, ys[1:]) if b - a > line_height]
    row_pitch = float(np.median(gaps)) if gaps else float(3 * line_height)
    max_vertical_reach = int(max(4 * line_height, min(10 * line_height, 2.2 * row_pitch)))

    def _overlaps_known_non_iban_ocr(band_box) -> bool:
        if not texts:
            return False
        bx, by, bw, bh = band_box
        band_area = max(1, bw * bh)
        covered_x = 0
        for item in texts:
            if item.confidence < 0.75:
                continue
            ix, iy, iw, ih = item.bounds
            if iy + ih <= by or iy >= by + bh or ix + iw <= bx or ix >= bx + bw:
                continue
            # If OCR already read non-numeric UI/toolbar/heading text here, it is not a missed IBAN.
            digits = sum(ch.isdigit() for ch in item.text)
            if digits >= 6:
                continue
            ov_x = min(bx + bw, ix + iw) - max(bx, ix)
            if ov_x > 0:
                covered_x += ov_x
        return covered_x >= 0.25 * bw or covered_x * bh >= 0.25 * band_area

    result = []
    # A browser's content boundary can fall anywhere inside a desktop capture.
    # Look for clipped long lines in the same column as three verified rows.
    if len({hit.value for hit in verified}) >= 3 and line_height >= 10:
        gray = cv2.cvtColor(image[:, left:right], cv2.COLOR_BGR2GRAY).astype(np.int16)
        edges = np.abs(np.diff(gray, axis=1)) >= 20
        active_rows = np.flatnonzero(edges.sum(axis=1) >= 3)
        last_prefix = None
        for band in np.split(active_rows, np.flatnonzero(np.diff(active_rows) > 2) + 1):
            if not band.size or band.size > line_height:
                continue
            y = int(band[0])
            if min(abs(y - hit.source_bounds[1]) for hit in verified) > max_vertical_reach:
                continue
            columns = np.flatnonzero(edges[band].any(axis=0))
            if columns[0] > line_height:
                continue
            # Reject textured wallpaper and text continuing into the column
            # from a fixed page heading.
            sample = gray[band]
            if np.count_nonzero(sample == np.median(sample)) < .42 * sample.size:
                continue
            band_bgr = image[y:int(band[-1]) + 1, left:right]
            if ref_bg is not None and band_bgr.size:
                band_bg = np.median(band_bgr.reshape(-1, 3), axis=0)
                if float(np.max(np.abs(band_bg - ref_bg))) > 22.0:
                    continue
            if ref_monochrome and band_bgr.size:
                band_chroma = band_bgr.max(axis=2).astype(np.int16) - band_bgr.min(axis=2).astype(np.int16)
                if int(np.count_nonzero(band_chroma > 45)) >= 10:
                    continue
            if left >= 24:
                gutter = image[y:int(band[-1])+1, left-24:left, 1].astype(np.int16)
                if np.count_nonzero(np.abs(np.diff(gutter, axis=1)) >= 20) > 2 * len(band):
                    continue
            wrapped = (last_prefix is not None and 0 < y - last_prefix <= line_height
                       and columns[-1] < 2 * line_height)
            if not wrapped and (columns[-1] < .70 * gray.shape[1] or edges[band].sum(axis=1).max() < 24):
                continue
            last_prefix = None if wrapped else int(band[-1])
            if any(span.bounds[1] <= y and span.bounds[1] + span.bounds[3] > band[-1]
                   and span.bounds[0] <= left + columns[0]
                   and span.bounds[0] + span.bounds[2] > left + columns[-1]
                   for hit in findings for span in hit.sources):
                continue
            width = int(columns[-1]) + 2 if wrapped else right - left
            bounds = clip((left, y, width, int(band[-1])-y+1), size, 2)
            if bounds is None or _overlaps_known_non_iban_ocr(bounds):
                continue
            result.append(geometric_finding(frame_id, bounds, Category.IBAN, _PARTIAL_IBAN_BASIS, 1.0))
    for top in (0, size[1] - edge):
        if min(abs(top - hit.source_bounds[1]) for hit in verified) > max_vertical_reach:
            continue
        box = (left, top, right - left, edge)
        area = region_view(image, box)
        background = np.median(area.reshape(-1, 3), axis=0).astype(np.uint8)
        if ref_bg is not None and float(np.max(np.abs(background.astype(np.float32) - ref_bg))) > 22.0:
            continue
        if np.count_nonzero(np.all(area == background, axis=2)) < .55 * area.shape[0] * area.shape[1]:
            continue
        if ref_monochrome:
            area_chroma = area.max(axis=2).astype(np.int16) - area.min(axis=2).astype(np.int16)
            if int(np.count_nonzero(area_chroma > 45)) >= 10:
                continue
        # Ignore horizontal table rules and empty bands. A clipped character
        # has both horizontal transitions and a contrasting ink colour.
        gray = cv2.cvtColor(area, cv2.COLOR_BGR2GRAY).astype(np.int16)
        active = np.flatnonzero(np.count_nonzero(np.abs(np.diff(gray, axis=1)) >= 20, axis=1) >= 3)
        if not active.size:
            continue
        if (top == 0 and active[0] > 4) or (top > 0 and active[-1] < edge - 5):
            continue
        bounds = (left, max(0, top + int(active[0]) - 2), right - left,
                  min(size[1] - top, int(active[-1]) + 3) - max(0, int(active[0]) - 2))
        if _overlaps_known_non_iban_ocr(bounds):
            continue
        # Keep this conservative edge strip separate from checksum-verified values.
        result.append(geometric_finding(frame_id, bounds, Category.IBAN, _PARTIAL_IBAN_BASIS, 1.0))
    return tuple(result)


def _visual_box_is_public_label(hit, labels):
    if hit.category not in ("visual:private_person", "visual:private_company"):
        return False
    bounds = hit.source_bounds
    return any(intersection_area(bounds, label) >= .75 * bounds[2] * bounds[3] for label in labels)


def _is_background_outside(image: Image, bounds: Rectangle, content: tuple[Rectangle, ...]) -> bool:
    x, y, width, height = bounds
    if min(width, height) <= 0:
        return False
    outside = np.ones((height, width), dtype=bool)
    for a, b, w, h in content:
        left, top = max(x, a), max(y, b)
        right, bottom = min(x + width, a + w), min(y + height, b + h)
        if left < right and top < bottom:
            outside[top-y:bottom-y, left-x:right-x] = False
    pixels = region_view(image, bounds)[outside]
    return not len(pixels) or bool(np.all(pixels == pixels[0]))


def _visual_conflicts_with_ocr(hit, texts, image, evidence) -> bool:
    category = hit.category
    if category not in ("visual:private_person", "visual:private_company", "visual:private_repo"):
        return False
    box = hit.source_bounds
    if not any(contains(region, box) for region in evidence):
        return False
    words = tuple(text for text in texts if intersection_area(box, text.bounds))
    if len(words) != 1:
        return False
    text, = words
    if text.confidence < .90:
        return False
    if category == "visual:private_repo":
        # A repository identifier may be a single slug, owner/name, URL or
        # token with punctuation. Keep all of those and uncertain OCR boxes.
        parts = text.text.strip().split()
        if len(parts) < 2 or not all(_PROSE_WORD.fullmatch(part) for part in parts):
            return False
    elif not any(pattern.fullmatch(text.text.strip()) for pattern in LABELS.values()):
        return False
    if intersection_area(box, text.bounds) < .65 * min(box[2]*box[3], text.bounds[2]*text.bounds[3]):
        return False
    # OCR silence alone does not clear a wide prediction. Pixels around
    # the identified text must contain no other visible content.
    text_area = clip(text.bounds, image.shape[1::-1], 3)
    return text_area is not None and _is_background_outside(image, box, (text_area,))


def _field_already_masked(field, findings, image, policy) -> bool:
    size = image.shape[1::-1]
    interior = field_interior(field.source_bounds)
    masks = tuple(box for hit in findings
                  if hit.category == field.category and policy.accepts(hit)
                  and not any(span.needs_location for span in hit.sources)
                  for box in mask_regions(hit, size, policy) if contains(interior, box))
    return bool(masks and _is_background_outside(image, interior, masks))


def _combine_visual_iban_hits(findings, visual_hits, size, policy):
    combined = list(findings)
    remaining = []
    for visual in visual_hits:
        box = visual.source_bounds
        matches = [i for i, finding in enumerate(combined)
                   if finding.category == Category.IBAN and valid_iban(finding.value) and policy.accepts(finding)
                   and any(contains(mask, box) or (
                       len(finding.sources) == 1
                       and intersection_area(mask, box) >= .75 * box[2] * box[3])
                           for mask in mask_regions(finding, size, policy))]
        if len(matches) != 1:
            remaining.append(visual)
            continue
        index, = matches
        finding = combined[index]
        masks = mask_regions(finding, size, policy)
        if not any(contains(mask, box) for mask in masks):
            enlarged = cover((*masks, box))
            combined[index] = replace(finding, bounds=enlarged, source_bounds=enlarged,
                                      sources=(replace(finding.sources[0], value_box=enlarged),))
    return (*combined, *remaining)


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


def _visual_email_on_empty_background(hit: SensitiveFinding, image: Image) -> bool:
    if hit.category != "visual:private_email":
        return False
    # Look beyond the detection box in case the model cropped part of a glyph.
    # Low contrast or an empty OCR result cannot substitute for this pixel check.
    context = clip(hit.source_bounds, image.shape[1::-1], 2)
    return context is not None and _plain_gradient(region_view(image, context))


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
        new_foreground = np.any(after != background, axis=2)
        if new_ink is None and np.count_nonzero(new_foreground & show) * 2 < np.count_nonzero(show):
            new_ink = new_foreground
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
            if not new_value:
                continue
            if np.any(show[top-y:bottom-y, left-x:right-x]):
                if len(new_value) < 4 and new_value in old_value:
                    return False
                if len(new_value) >= 4 and any(old_value[i:i + 4] in new_value for i in range(len(old_value) - 3)):
                    return False
            if len(new_value) >= 2:
                # Pad only benign replacement boxes by 2px so anti-aliased glyph edges are covered.
                p_left, p_top = max(a - 2, x), max(b - 2, y)
                p_right, p_bottom = min(a + u + 2, x + w), min(b + v + 2, y + h)
                recognized[p_top-y:p_bottom-y, p_left-x:p_right-x] = True
    if not np.any(visible_ink):
        return False
    uncovered_ink = int(np.count_nonzero(visible_ink & ~recognized))
    total_visible_ink = int(np.count_nonzero(visible_ink))
    if uncovered_ink > 0 and uncovered_ink * 20 > total_visible_ink:
        return False
    # OCR gives positive evidence of current content. Each non-trivial visible component must
    # also change shape or position, even if the old value was recoloured.
    count, components, stats, _ = cv2.connectedComponentsWithStats(visible_ink.astype(np.uint8), connectivity=8)
    changed = np.bincount(components[visible_ink & ~old_ink], minlength=count)
    return bool(all(changed[idx] > 0 or stats[idx, cv2.CC_STAT_AREA] <= 3 for idx in range(1, count)))


def moved_label(prior: SensitiveFinding, shift: tuple[int, int]):
    if not prior.label_sources:
        return None
    block = prior.label_sources[0].block
    dx, dy = shift
    words = tuple(replace(word, bounds=translate(word.bounds, shift)) for word in block.words) if block.words is not None else None
    return replace(block, bounds=translate(block.bounds, shift),
                   polygon=tuple((x+dx, y+dy) for x, y in block.polygon), words=words)


def _merge_context_findings(primary, secondary, size, policy):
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
    for hit in secondary:
        if hit in merged:
            continue
        if not hit.value or not policy.accepts(hit) or any(span.needs_location for span in hit.sources):
            merged.append(hit)
            continue
        boxes = mask_regions(hit, size, policy)
        for index, prior in enumerate(merged):
            if (prior.category != hit.category or prior.value != hit.value or not policy.accepts(prior)
                    or any(span.needs_location for span in prior.sources)):
                continue
            known = mask_regions(prior, size, policy)
            if all(any(contains(mask, box) for mask in known) for box in boxes):
                break
            if len(prior.sources) == len(hit.sources) == 1 and intersection_area(known[0], boxes[0]) >= .85 * max(
                    known[0][2] * known[0][3], boxes[0][2] * boxes[0][3]):
                # Same value in the same location. Keep all the pixels found by both scans.
                bounds = cover((*known, *boxes))
                merged[index] = replace(prior, bounds=bounds, source_bounds=bounds,
                                        sources=(replace(prior.sources[0], value_box=bounds),))
                break
        else:
            merged.append(hit)
    return tuple(merged)
