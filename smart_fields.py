"""Local, label-anchored detection of occupied rectangular input controls."""
import re

import cv2
import numpy as np

from regional import contains, region_view
from sensitive import INPUT_FIELD, clip, geometric_finding, intersection_area
from sensitive_rules import API_UI_WORDS, Category, PASSWORD_UI_WORDS, PLACEHOLDERS, _normalize_ui_word


LABELS = {
    Category.PASSWORD: re.compile(r"(?:şifre|sifre|parola|password|passphrase)[ \t]*[:=]?", re.I),
    Category.API_KEY: re.compile(r"(?:api[ _-]+key|secret[ _-]+key|access[ _-]+token)[ \t]*[:=]?", re.I),
    Category.IBAN: re.compile(r"iban[ \t]*[:=]?", re.I),
}
EDGE_KERNEL = np.ones((3, 3), dtype=np.uint8)


def field_interior(box):
    left, top, width, height = box
    return left + 4, top + 3, width - 8, height - 6


_PLACEHOLDER_PHRASES = ("giriniz", "girin", "yazınız", "yaziniz", "enter ", "type ", "your ", "şifreniz", "sifreniz", "parolanız", "parolaniz")


def _is_ui_placeholder(text: str) -> bool:
    norm = _normalize_ui_word(text.strip("[]()<> .,!?:;"))
    if not norm:
        return False
    if norm in PLACEHOLDERS or norm in PASSWORD_UI_WORDS or norm in API_UI_WORDS:
        return True
    if any(phrase in norm for phrase in _PLACEHOLDER_PHRASES):
        return True
    words = norm.split()
    return bool(words) and all(w in PLACEHOLDERS or w in PASSWORD_UI_WORDS or w in API_UI_WORDS for w in words)


def _occupied(image, interior, texts):
    inside = [item.text.strip() for item in texts if contains(interior, item.bounds)]
    if inside and all(_is_ui_placeholder(text) for text in inside):
        return False
    if any(text.casefold() in PLACEHOLDERS for text in inside):
        return False
    gray = cv2.cvtColor(region_view(image, interior), cv2.COLOR_BGR2GRAY).astype(np.int16)
    ink = (np.abs(gray - np.median(gray)) >= 25).astype(np.uint8)
    _, _, components, _ = cv2.connectedComponentsWithStats(ink)
    evidence = [area for _, _, w, h, area in components[1:] if 2 <= w < interior[2] // 2
                and 2 <= h < interior[3] and area >= 4]
    return len(evidence) >= (2 if inside else 3)


def find_fields(frame_id, image, texts):
    size = image.shape[1::-1]
    for label in texts:
        category = next((key for key, pattern in LABELS.items() if pattern.fullmatch(label.text.strip())), None)
        if category is None:
            continue
        x, y, w, h = label.bounds
        search = clip((x - 6, y - h, w + min(520, 24*h), 5*h), size)
        if search is None:
            continue
        a, b, _, _ = search
        gray = cv2.cvtColor(region_view(image, search), cv2.COLOR_BGR2GRAY)
        edges = cv2.morphologyEx(cv2.Canny(gray, 20, 60), cv2.MORPH_CLOSE, EDGE_KERNEL)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for contour in contours:
            left, top, width, height = cv2.boundingRect(contour)
            if (not (max(45, 3*h) <= width <= 520 and max(14, .75*h) <= height <= 3*h and width >= 2.2*height)
                    or left < 1 or top < 1 or left+width >= gray.shape[1] or top+height >= gray.shape[0]
                    or cv2.contourArea(contour) < .75*width*height):
                continue
            left += a
            top += b
            side_gap, below_gap = left - x - w, top - y - h
            same_row = abs((top + height/2) - (y + h/2)) <= .65*h and 0 <= side_gap <= 4*h
            # OCR polygons include whitespace and can slightly overlap an otherwise
            # distinct border below the label.
            below = abs(left - x) <= 1.25*h and -max(4, .2*h) <= below_gap <= 2*h
            if not (same_row or below):
                continue
            box = (left, top, width, height)
            if any(intersection_area(box, other) >= .84 * min(width*height, other[2]*other[3])
                   for other, _ in candidates):
                continue
            candidates.append((box, side_gap if same_row else below_gap))
        candidates.sort(key=lambda item: item[1])
        if not candidates or (len(candidates) > 1 and candidates[1][1] - candidates[0][1] <= h):
            continue
        box, _ = candidates[0]
        interior = field_interior(box)
        if _occupied(image, interior, texts):
            yield geometric_finding(frame_id, box, category, INPUT_FIELD,
                                    label.confidence, label)
