from dataclasses import replace
import re

import cv2
import numpy as np
import pytest

import visual_yolo
from iban_registry import IBAN_FORMATS
from masking import MaskPolicy
from ocr import OcrResult, OcrWord
from ocr_worker import Scan
from safe_frame import CaptureSource, SafeFrameManager
from sensitive_eval import block
from sensitive_rules import Category, Status, find_matches
from visual_yolo import YoloDetector, YoloHit, YoloResult, _document_tiles, _merge_screen_documents, detect_qr_codes


def test_all_registered_iban_prefixes_and_check_digits():
    assert len(IBAN_FORMATS) == 89
    for country, spec in IBAN_FORMATS.items():
        fields = re.findall(r"(\d+)!([nac])", spec)[1:]
        bban = "".join(("A" if kind == "a" else "0") * int(n) for n, kind in fields)
        numerical = "".join(str(ord(c) - 55) if c.isalpha() else c for c in bban + country + "00")
        iban = country + f"{98 - int(numerical) % 97:02d}" + bban
        for value in (iban, " ".join(iban[i:i+4] for i in range(0, len(iban), 4))):
            text = f"IBAN: {value} Next field:"
            matches = [m for m in find_matches(text, set())
                       if m.category == Category.IBAN and m.status == Status.VERIFIED]
            assert [(m.value, text[m.start:m.end]) for m in matches] == [(iban, value)], country
        invalid = iban[:2] + "00" + bban
        assert not any(m.category == Category.IBAN and m.status == Status.VERIFIED
                       for m in find_matches(invalid, set())), country


@pytest.mark.parametrize("pan", [
    "4242 4242 4242 4242", "4000 0566 5566 5556", "5555 5555 5555 4444",
    "2223 0031 2200 3222", "5200 8282 8282 8210", "5105 1051 0510 5100",
    "3782 822463 10005",
])
def test_pan_covers_only_value_in_merged_table_cell(pan):
    text = pan + " 123 12/30"
    image = np.full((100, 470, 3), 230, np.uint8)
    words = []
    start = 0
    x = 20
    for token in text.split():
        width = len(token) * 15
        bounds = (x, 40, width, 20)
        for k in range(x+2, x+width-2, 3):
            image[44:57, k] = 30
        words.append(OcrWord(start, start+len(token), bounds))
        start += len(token)+1
        x += width+15
    row = replace(block(text, (20, 40, x-35, 20)), words=tuple(words))
    size = image.shape[1::-1]
    bounds = (0, 0, *size)
    manager = SafeFrameManager(CaptureSource("test", bounds, bounds), MaskPolicy(padding=0))
    assert manager.queue(1, 1) and manager.begin(1)
    assert manager.complete(Scan(1, image, False, OcrResult((row,), input_sizes=(size,)), 30))
    output = manager.output()
    assert [mask.category for mask in output.masks] == [Category.CARD]
    for word in words[:-2]:
        x, y, w, h = word.bounds
        assert not np.any(output.image[y:y+h, x:x+w])
    for word in words[-2:]:
        x, y, w, h = word.bounds
        np.testing.assert_array_equal(output.image[y:y+h, x:x+w], image[y:y+h, x:x+w])


def test_pan_candidates_do_not_join_table_rows_or_split_order_numbers():
    rows = "4242 4242 4242 4242\n4000 0566 5566 5556"
    values = [m.value for m in find_matches(rows, set())
              if m.category == Category.CARD and m.status == Status.VERIFIED]
    assert values == ["4242424242424242", "4000056655665556"]
    assert not any(m.category == Category.CARD and m.status == Status.VERIFIED
                   for m in find_matches("Order ID: 4242 4242 4242 4242 123 12/30", set()))


def _qr_scene(y):
    code = cv2.resize(cv2.QRCodeEncoder_create().encode("SGI synthetic fixture"),
                      None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
    image = np.full((460, 500, 3), 245, np.uint8)
    start, end = max(0, y), min(len(image), y+len(code))
    image[start:end, 140:140+code.shape[1]] = code[start-y:end-y, :, None]
    return image


def test_qr_with_two_finders_detected_without_decoding():
    image = _qr_scene(390)
    hits = detect_qr_codes(image)
    assert len(hits) == 1 and hits[0].label == "qr_code"
    assert hits[0].score == .9
    x, y, w, h = hits[0].bounds
    ink = image[:, :, 0] == 0
    ink[y:y+h, x:x+w] = False
    assert not ink.any()
    # Even two convincing finder-shaped icons need a timing line.
    ordinary = np.full_like(image, 245)
    for x in (140, 224):
        ordinary[390:432, x:x+42] = 0
        ordinary[396:426, x+6:x+36] = 245
        ordinary[402:420, x+12:x+30] = 0
    assert not detect_qr_codes(ordinary)


def test_full_frame_scan_carries_clipped_qr_even_when_detector_returns_no_hit():
    first, cropped = _qr_scene(130), _qr_scene(-80)
    size = first.shape[1::-1]
    box = (0, 0, *size)
    manager = SafeFrameManager(CaptureSource("test", box, box), MaskPolicy(padding=0), yolo=True)
    for i, image, hits in ((1, first, detect_qr_codes(first)), (2, cropped, ())):
        assert manager.queue(i, i) and manager.begin(i)
        assert manager.complete(Scan(i, image, False, OcrResult(input_sizes=(size,)), 30,
                                     yolo=YoloResult(i, size, hits)))
    out = manager.output()
    assert out.frame_id == 2
    # Check the white modules too, so already black code pixels cannot pass.
    assert not out.image[:75, 152:302].any()
    np.testing.assert_array_equal(out.image[:, :135], cropped[:, :135])
    np.testing.assert_array_equal(out.image[130:304, 140:314], cropped[130:304, 140:314])


def test_document_boxes_conserve_overlap_edges_and_separate_small_cards():
    size = (1056, 1320)
    assert len(_document_tiles(size, 640)) == 4
    hits = (YoloHit((20, 20, 200, 110), "credit_card", .8),
            YoloHit((40, 31, 210, 118), "credit_card", .7),
            YoloHit((300, 380, 67, 41), "id_card", .7))
    payment, identity = _merge_screen_documents(hits, size)
    x, y, w, h = payment.bounds
    assert x < 20 and y < 20 and x+w > 250 and y+h > 149
    assert identity.label == "id_card" and identity.bounds[0] > 285
    overlapping_categories = (hits[0], YoloHit(hits[0].bounds, "id_card", .9))
    assert {hit.label for hit in _merge_screen_documents(overlapping_categories, size)} == {
        "credit_card", "id_card",
    }


def test_document_tiles_recover_small_hits_and_only_repeat_changed_tiles(monkeypatch):
    detector = YoloDetector.__new__(YoloDetector)
    detector.input_name = "images"
    detector._last_input = None
    seen = []

    class FakeModel:
        def run(self, *_):
            return ()

    def fake_decode(outputs, size, **kwargs):
        seen.append(size)
        return (YoloHit((120, 130, 48, 30), "id_card", .82),) if size == (818, 818) else ()

    detector.session = FakeModel()
    monkeypatch.setattr(visual_yolo, "decode_yolo_outputs", fake_decode)
    blank = np.full((1320, 1056, 3), 220, np.uint8)
    assert not detector.scan(0, blank, qr_fallback=False).hits and len(seen) == 1
    seen.clear()
    image = np.random.default_rng(55).integers(20, 240, blank.shape, dtype=np.uint8)
    first = detector.scan(1, image, qr_fallback=False)
    assert len(first.hits) == 4 and len(seen) == 5
    changed = image.copy()
    changed[0, 0] = 100
    second = detector.scan(2, changed, qr_fallback=False)
    assert second.hits == first.hits and len(seen) == 7
    repeated = detector.scan(3, changed, qr_fallback=False)
    assert repeated.reused and len(seen) == 7
