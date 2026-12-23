from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
import re
from time import perf_counter
from typing import TYPE_CHECKING
from unicodedata import combining, east_asian_width

import cv2
import numpy as np

from config import SENSITIVE_DEFAULTS, SensitiveConfig
from sensitive_rules import API_ASSIGNMENT_LABEL, KEY_VALUE, Category, Match, Status, find_matches

INPUT_FIELD = "input-field"
VISUAL_MODEL = "visual-model"
YOLO_MODEL = "yolo-model"

if TYPE_CHECKING:
    from change_detection import Rectangle
    from ocr import Image, OcrResult, OcrText


@dataclass(frozen=True)
class SourceSpan:
    block: OcrText = field(repr=False)
    start: int
    end: int
    value_box: Rectangle | None = None

    @property
    def bounds(self) -> Rectangle:
        return self.value_box if self.value_box is not None else self.block.bounds

    @property
    def needs_location(self) -> bool:
        return (self.block.words is not None and self.value_box is None
                and bool(self.block.text[:self.start].strip() or self.block.text[self.end:].strip()))


@dataclass(frozen=True)
class SensitiveFinding:
    frame_id: int
    category: Category | str
    status: Status
    basis: str
    text: str = field(repr=False)
    value: str = field(repr=False)
    sources: tuple[SourceSpan, ...]
    label_sources: tuple[SourceSpan, ...]
    ocr_confidence: float
    source_bounds: Rectangle
    bounds: Rectangle


@dataclass(frozen=True)
class SensitiveResult:
    frame_id: int
    findings: tuple[SensitiveFinding, ...]
    elapsed_ms: float
    ocr_failed: bool = False

    def for_frame(self, frame_id: int) -> tuple[SensitiveFinding, ...]:
        return self.findings if frame_id == self.frame_id else ()


@dataclass(frozen=True)
class TextWindow:
    text: str = field(repr=False)
    spans: tuple[tuple[int, int, OcrText], ...]
    line_breaks: tuple[int, ...] = ()

    def sources(self, start: int, end: int) -> tuple[SourceSpan, ...]:
        spans = []
        for left, right, block in self.spans:
            if left < end and right > start:
                offset = len(block.text) - len(block.text.lstrip())
                spans.append(SourceSpan(block, max(start, left) - left + offset, min(end, right) - left + offset))
        return tuple(spans)


def cover(boxes: Sequence[Rectangle]) -> Rectangle:
    left = min(box[0] for box in boxes)
    top = min(box[1] for box in boxes)
    right = max(x + w for x, _, w, _ in boxes)
    bottom = max(y + h for _, y, _, h in boxes)
    return left, top, right - left, bottom - top


def intersection_area(first: Rectangle, second: Rectangle) -> int:
    x, y, w, h = first
    a, b, u, v = second
    return max(0, min(x + w, a + u) - max(x, a)) * max(0, min(y + h, b + v) - max(y, b))


def _value_box(span: SourceSpan, image: Image) -> Rectangle | None:
    block = span.block
    if not span.needs_location or not block.words:
        return None
    start, end = span.start, span.end
    while start < end and block.text[start].isspace():
        start += 1
    while end > start and block.text[end-1].isspace():
        end -= 1
    selected = [word for word in block.words if word.start < end and word.end > start]
    if not selected or selected[0].start != start or selected[-1].end != end:
        return None
    if any(block.text[a.end:b.start].strip() or a.end > b.start for a, b in zip(selected, selected[1:])):
        return None
    x, y, w, h = block.bounds
    if clip(block.bounds, image.shape[1::-1]) != block.bounds:
        return None
    area = image[y:y+h, x:x+w]
    palette, counts = np.unique(area.reshape(-1, 3), axis=0, return_counts=True)
    dominant = int(counts.argmax())
    if 2 * counts[dominant] <= w * h:
        return None
    foreground = np.any(area != palette[dominant], axis=2)
    ink = foreground.any(axis=0)

    def cut(left, right):
        left_center = left.bounds[0] + left.bounds[2] / 2 - x
        right_center = right.bounds[0] + right.bounds[2] / 2 - x
        estimate = (left.bounds[0] + left.bounds[2] + right.bounds[0]) / 2 - x
        # Require the actual gap to lie between the two model boxes, allowing
        # one pixel for rounded coordinates. A gap inside a word is not evidence.
        low = left.bounds[0] + left.bounds[2] - x - 1
        high = right.bounds[0] - x + 1
        choices = [col for col in range(max(1, low), min(w-1, high) + 1) if left_center < col < right_center]
        gaps = [col for col in choices if not ink[col]]
        if gaps:
            return min(gaps, key=lambda col: abs(col-estimate))
        # Adjacent glyphs can occupy neighboring columns without a blank
        # column. Accept only a cut that leaves every connected stroke whole.
        _, _, components, _ = cv2.connectedComponentsWithStats(foreground.astype(np.uint8), connectivity=8)
        seams = [col for col in choices if not any(a < col < a + width for a, _, width, _, _ in components[1:])]
        return min(seams, key=lambda col: abs(col-estimate)) if seams else _cell_cut(block, ink, right.start, choices)

    before = next((word for word in reversed(block.words) if word.end <= start), None)
    after = next((word for word in block.words if word.start >= end), None)
    if (block.text[:start].strip() and (before is None or block.text[before.end:start].strip())
            or block.text[end:].strip() and (after is None or block.text[end:after.start].strip())):
        return None
    left = cut(before, selected[0]) if before else 0
    right = cut(selected[-1], after) if after else w
    if left is None or right is None or left >= right or not np.any(ink[left:right]):
        return None
    return x + int(left), y, int(right-left), h


def _cell_cut(block: OcrText, ink: np.ndarray, boundary: int, choices: list[int]) -> int | None:
    """Verify a fixed-pitch grid against model positions and a visible empty cell."""
    words = block.words
    if (not choices or words is None or len(words) < 6 or any(char != " " and (not char.isprintable() or combining(char)
            or east_asian_width(char) in ("W", "F")) for char in block.text)):
        return None
    x, _, w, h = block.bounds
    offsets = np.array([(word.start + word.end) / 2 for word in words])
    centers = np.array([word.bounds[0] + word.bounds[2] / 2 - x for word in words])
    pitch, origin = np.polyfit(offsets, centers, 1)
    if not 3 <= pitch <= h:
        return None
    gaps = np.flatnonzero(np.diff(~ink, prepend=False, append=False)).reshape(-1, 2)
    verified = set()
    for spaces in re.finditer(r"(?<=\S) +(?=\S)", block.text):
        # A real space must occupy a whole cell on the same grid. This anchors
        # the pixel edge without interpolating from the width of the OCR line.
        for left, right in gaps:
            if abs(left - (origin + spaces.start()*pitch)) > max(2, .2*pitch):
                continue
            step = (right - left) / len(spaces[0])
            if abs(step - pitch) > .12 * pitch:
                continue
            anchored = left - spaces.start()*step
            residual = np.abs(centers - (anchored + offsets*step))
            if (np.count_nonzero(residual <= max(1, .25*step)) < max(5, len(words)-1)
                    or anchored < -2 or anchored + len(block.text)*step > w+2):
                continue
            position = anchored + boundary*step
            rounded = round(position)
            if abs(rounded-position) <= .15 and rounded in choices:
                verified.add(rounded)
    return verified.pop() if len(verified) == 1 else None


def clip(box: Rectangle, frame_size: tuple[int, int], padding: int = 0) -> Rectangle | None:
    x, y, w, h = box
    width, height = frame_size
    left, top = max(0, x - padding), max(0, y - padding)
    right, bottom = min(width, x + w + padding), min(height, y + h + padding)
    return (left, top, right - left, bottom - top) if right > left and bottom > top else None


def text_rows(blocks: Sequence[OcrText]) -> list[list[list[OcrText]]]:
    grouped_by_text: dict[str, list[OcrText]] = {}
    for block in sorted(blocks, key=lambda item: item.confidence, reverse=True):
        _, _, w, h = block.bounds
        if not block.text.strip() or min(w, h) <= 0:
            continue
        copies = grouped_by_text.setdefault(block.text.strip(), [])
        if not any(intersection_area(item.bounds, block.bounds) >= 0.8 * min(w * h, item.bounds[2] * item.bounds[3])
                   for item in copies):
            copies.append(block)

    distinct = (block for copies in grouped_by_text.values() for block in copies)
    rows: list[list[OcrText]] = []
    for block in sorted(distinct, key=lambda item: (item.bounds[1] + item.bounds[3] / 2, item.bounds[0])):
        _, y, _, h = block.bounds
        if rows:
            _, top, _, height = rows[-1][0].bounds
            if min(y + h, top + height) - max(y, top) >= 0.5 * min(h, height):
                rows[-1].append(block)
                continue
        rows.append([block])

    result = []
    for row in rows:
        runs: list[list[OcrText]] = []
        for block in sorted(row, key=lambda item: item.bounds[0]):
            if runs:
                x, _, w, h = runs[-1][-1].bounds
                # A tall OCR artefact must not bridge distant text on a normal line.
                if block.bounds[0] - (x + w) <= max(16, 2 * min(h, block.bounds[3])):
                    runs[-1].append(block)
                    continue
            runs.append([block])
        result.append(runs)
    return result


def build_window(*rows: Sequence[OcrText]) -> TextWindow:
    parts = []
    offsets = []
    position = 0
    line_breaks = []
    for row in rows:
        if parts:
            line_breaks.append(position)
            parts.append("\n")
            position += 1
        for index, block in enumerate(row):
            if index:
                parts.append(" ")
                position += 1
            text = block.text.strip()
            parts.append(text)
            offsets.append((position, position + len(text), block))
            position += len(text)
    return TextWindow("".join(parts), tuple(offsets), tuple(line_breaks))


def nearby(first: Sequence[OcrText], second: Sequence[OcrText]) -> bool:
    x, y, w, h = cover([block.bounds for block in first])
    a, b, u, v = cover([block.bounds for block in second])
    line_height = max(h, v)
    return (b > y and b - (y + h) <= line_height
            and min(x + w, a + u) - max(x, a) >= -line_height
            and (abs(x - a) <= 2 * line_height or x <= a <= x + w))


def separated_api_field(label: OcrText, value: OcrText) -> bool:
    if not API_ASSIGNMENT_LABEL.fullmatch(label.text.strip()):
        return False
    x, y, w, h = label.bounds
    a, b, _, v = value.bounds
    height = min(h, v)
    raw = value.text.strip()
    return (0 < a - x - w <= min(160, 6 * height) and max(h, v) <= 2 * height
            and min(y + h, b + v) - max(y, b) >= 0.75 * height
            and KEY_VALUE.fullmatch(raw) is not None
            and any(char.isalpha() for char in raw) and any(char.isdigit() for char in raw))


def _wide_same_line_pair(left: Sequence[OcrText], right: Sequence[OcrText]) -> bool:
    """Allow bridging moderately wider horizontal gaps on the same line for split numeric/IBAN/card values."""
    a = left[-1].bounds
    b = right[0].bounds
    gap = b[0] - (a[0] + a[2])
    min_h = min(a[3], b[3])
    if not (0 < gap <= max(48, 3 * min_h)):
        return False
    if max(a[3], b[3]) > 2 * min_h:
        return False
    if min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]) < 0.6 * min_h:
        return False
    left_text = left[-1].text.strip()
    right_text = right[0].text.strip()
    if not left_text or not right_text or left_text[-1] in (":", "="):
        return False
    return any(ch.isdigit() for ch in left_text) and any(ch.isdigit() for ch in right_text)


def text_windows(blocks: Sequence[OcrText]) -> Iterator[TextWindow]:
    rows = text_rows(blocks)
    for index, row in enumerate(rows):
        for left, right in zip(row, row[1:]):
            if separated_api_field(left[-1], right[0]):
                yield build_window((left[-1], right[0]))
            elif _wide_same_line_pair(left, right):
                yield build_window((*left, *right))
        if len(row) >= 3:
            merged_runs: list[OcrText] = list(row[0])
            bridged = False
            for prev_run, next_run in zip(row, row[1:]):
                if _wide_same_line_pair(prev_run, next_run):
                    merged_runs.extend(next_run)
                    bridged = True
                else:
                    if bridged and len(merged_runs) > len(prev_run):
                        yield build_window(merged_runs)
                    merged_runs = list(next_run)
                    bridged = False
            if bridged:
                yield build_window(merged_runs)
        for run in row:
            single = build_window(run)
            yield single
            # Some OCR boxes overlap by one character: "API_KEY: S" + "Synthetic...".
            # Keep original offsets so the entire second box is protected.
            for left, right in zip(run, run[1:]):
                label, value = left.text.strip(), right.text.strip()
                if (label and value.startswith(label[-1]) and KEY_VALUE.fullmatch(value)
                        and API_ASSIGNMENT_LABEL.fullmatch(label[:-1].rstrip())
                        and intersection_area(left.bounds, right.bounds)):
                    pair = build_window((left, right))
                    yield replace(pair, text=label[:-1] + "  " + value)
            if index + 1 < len(rows):
                for next_run in rows[index + 1]:
                    if nearby(run, next_run):
                        yield build_window(run, next_run)
                        if index + 2 < len(rows) and "iban" in single.text.casefold():
                            x, _, _, h = next_run[0].bounds
                            for last_run in rows[index + 2]:
                                a, _, _, v = last_run[0].bounds
                                if abs(x - a) <= max(h, v) and nearby(next_run, last_run):
                                    yield build_window(run, next_run, last_run)


def priority(match: Match) -> tuple[bool, bool, bool, int, bool, int]:
    status = {Status.VERIFIED: 3, Status.CANDIDATE: 2, Status.SUSPECTED: 1, Status.INVALID: 0}
    strong = (match.category == Category.IBAN and match.status == Status.VERIFIED
              or match.category == Category.API_KEY and match.status == Status.CANDIDATE)
    secret_context = match.category in (Category.PASSWORD, Category.API_KEY) and match.label_span is not None
    return (match.status != Status.INVALID, strong, secret_context, status[match.status],
            match.label_span is not None, match.end - match.start)


def duplicates(first: SensitiveFinding, second: SensitiveFinding) -> bool:
    if any(a.block is b.block and a.start < b.end and b.start < a.end for a in first.sources for b in second.sources):
        return True
    if first.category == second.category and first.value == second.value:
        _, _, w, h = first.source_bounds
        _, _, u, v = second.source_bounds
        return intersection_area(first.source_bounds, second.source_bounds) >= 0.7 * min(w * h, u * v)
    return False


def analyze_sensitive(frame_id: int, ocr: OcrResult, frame_size: tuple[int, int],
                      config: SensitiveConfig = SENSITIVE_DEFAULTS, *, image: Image | None = None) -> SensitiveResult:
    started = perf_counter()
    candidates: list[tuple[Match, SensitiveFinding]] = []
    if ocr.error is None:
        for window in text_windows(ocr.texts):
            for match in find_matches(window.text, {end for _, end, _ in window.spans}):
                if window.line_breaks:
                    start = match.label_span[0] if match.label_span else match.start
                    if not start <= window.line_breaks[0] <= window.line_breaks[-1] < match.end or match.status == Status.INVALID:
                        continue
                    if len(window.line_breaks) == 2 and (match.category != Category.IBAN
                            or match.status != Status.VERIFIED or match.label_span is None
                            or match.start >= window.line_breaks[0]):
                        continue
                sources = window.sources(match.start, match.end)
                if not sources:
                    continue
                if image is not None:
                    sources = tuple(replace(span, value_box=_value_box(span, image)) for span in sources)
                source_bounds = clip(cover([span.bounds for span in sources]), frame_size)
                if source_bounds is None:
                    continue
                labels = ()
                if match.label_span:
                    labels = window.sources(*match.label_span)
                bounds = clip(source_bounds, frame_size, config.padding)
                assert bounds is not None
                finding = SensitiveFinding(frame_id, match.category, match.status, match.basis,
                                           window.text[match.start:match.end], match.value, sources, labels,
                                           min(span.block.confidence for span in sources), source_bounds, bounds)
                candidates.append((match, finding))

    kept: list[SensitiveFinding] = []
    # ponytail: pairwise deduplication suits OCR from one screen; index if candidate counts grow.
    for _, finding in sorted(candidates, key=lambda item: priority(item[0]), reverse=True):
        index = next((i for i, other in enumerate(kept) if duplicates(finding, other)), None)
        if index is None:
            kept.append(finding)
        elif finding.label_sources and not kept[index].label_sources:
            other = kept[index]
            if finding.category == other.category and finding.value == other.value:
                kept[index] = replace(other, label_sources=finding.label_sources)
    kept.sort(key=lambda hit: (hit.source_bounds[1], hit.source_bounds[0], hit.sources[0].start))
    return SensitiveResult(frame_id, tuple(kept), (perf_counter() - started) * 1000, ocr.error is not None)


def geometric_finding(frame_id, bounds, category: Category | str, basis, confidence, label=None):
    from ocr import OcrText

    x, y, w, h = bounds
    polygon = ((x, y), (x+w-1, y), (x+w-1, y+h-1), (x, y+h-1))
    block = OcrText("", confidence, polygon, bounds)
    labels = (SourceSpan(label, 0, len(label.text)),) if label is not None else ()
    return SensitiveFinding(frame_id, category, Status.CANDIDATE, basis, "", "", (SourceSpan(block, 0, 0),),
                            labels, confidence, bounds, bounds)
