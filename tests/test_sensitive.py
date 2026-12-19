import numpy as np
import pytest

from config import SensitiveConfig
from metrics import FrameMetrics
from ocr import OcrResult
from preview import SENSITIVE_STYLES, show_preview
from sensitive import analyze_sensitive
from sensitive_eval import (API_SAMPLE, CARD_SAMPLE, EMAIL_SAMPLE, GITHUB_SAMPLE, IBAN_SAMPLE,
                            PASSWORD_SAMPLE, PHONE_SAMPLE, TCKN_SAMPLE, block)
from sensitive_rules import Category, Status


def scan(*blocks, frame_id=7, size=(800, 600), padding=12, error=None):
    return analyze_sensitive(frame_id, OcrResult(blocks, error=error), size, SensitiveConfig(padding))


def test_overlapping_api_label_repeats_first_character_of_value():
    label = block("API_KEY: S", (146, 276, 134, 29))
    value = block("Synthetic-Local-Stage1-Tab-C3", (265, 276, 388, 28))
    hit, = scan(label, value).findings
    assert hit.category == Category.API_KEY and hit.source_bounds == value.bounds
    assert hit.value == value.text
    assert not scan(label, block(value.text, (300, 276, 388, 28))).findings


@pytest.mark.parametrize(("category", "text", "expected"), [
    (Category.TCKN, TCKN_SAMPLE, Status.VERIFIED),
    (Category.TCKN, "TCKN: 12345678951", Status.INVALID),
    (Category.TCKN, "T.C. Kimlik No: 123 456 789 50", Status.VERIFIED),
    (Category.TCKN, "Formda Kimlik No: 12345678950 kullanildi.", Status.VERIFIED),
    (Category.TCKN, "Ref: 12345678950", None),
    (Category.TCKN, "TCKN: 02345678950", Status.INVALID),
    (Category.TCKN, "TCKN: 12345678961", Status.INVALID),  # 11th digit only matches the wrong 10th.
    (Category.TCKN, "A12345678950B", None),
    (Category.TCKN, "999 12345678950 888", None),
    (Category.CARD, CARD_SAMPLE, Status.VERIFIED),
    (Category.CARD, "Kart: 4242424242424243", Status.INVALID),
    (Category.CARD, "Kredi Kartı: 4242-4242-4242-4242", Status.VERIFIED),
    (Category.CARD, "Odeme icin card: 4242 4242 4242 4242 kullanildi.", Status.VERIFIED),
    (Category.CARD, "Order ID: 4242424242424242", None),
    (Category.CARD, "Kart: 0000000000000000", Status.INVALID),
    (Category.CARD, "Kart: 424242424242", Status.INVALID),
    (Category.CARD, "54242424242424242979", None),
    (Category.CARD, "4" + "0" * 11 + "6", Status.VERIFIED),
    (Category.CARD, "4" + "0" * 17 + "6", Status.VERIFIED),
    (Category.IBAN, IBAN_SAMPLE, Status.VERIFIED),
    (Category.IBAN, "TR13000000A12B3456CDE78901", Status.INVALID),
    (Category.IBAN, "iban: tr12 0000 00a1 2b34 56cd e789 01", Status.VERIFIED),
    (Category.IBAN, f"Havale icin {IBAN_SAMPLE} kullanildi.", Status.VERIFIED),
    (Category.IBAN, "TR2026 raporu hazir.", None),
    (Category.IBAN, "IBAN: TR12 0000 00A1", Status.INVALID),
    (Category.IBAN, IBAN_SAMPLE + "99", Status.INVALID),
    (Category.IBAN, IBAN_SAMPLE + " 99", Status.INVALID),
    (Category.IBAN, "TR" + "81" + "000009" + IBAN_SAMPLE[10:], Status.INVALID),
    (Category.EMAIL, EMAIL_SAMPLE, Status.CANDIDATE),
    (Category.EMAIL, "demo..user@example.invalid", None),
    (Category.EMAIL, "demo.user+trial @ sample-domain . invalid", Status.CANDIDATE),
    (Category.EMAIL, "Adres: <demo_user+test@a-b.example.invalid>.", Status.CANDIDATE),
    (Category.EMAIL, "demo@[database] veya dosya@example", None),
    (Category.EMAIL, "demo@example-.invalid", None),
    (Category.PHONE, "5000000031", Status.CANDIDATE),
    (Category.PHONE, "Tel: 0500000003", Status.INVALID),
    (Category.PHONE, "Arayin +90 (500) 000-00-31", Status.CANDIDATE),
    (Category.PHONE, "(0500) 000-00-31", Status.CANDIDATE),
    (Category.PHONE, "+90 (0500) 000-00-31", None),
    (Category.PHONE, "Cep: 0500 000 00 31", Status.CANDIDATE),
    (Category.PHONE, "SKU: 5000000031", None),
    (Category.PHONE, "+45 5000000031", None),
    (Category.PHONE, "90 500 000 00 31", None),
    (Category.PHONE, "5000000031 42", None),
    (Category.PHONE, "Telefon: 05000000000", Status.INVALID),
    (Category.PASSWORD, f"password: {PASSWORD_SAMPLE}", Status.SUSPECTED),
    (Category.PASSWORD, f"password {PASSWORD_SAMPLE}", Status.SUSPECTED),
    (Category.PASSWORD, "password: ********", Status.SUSPECTED),
    (Category.PASSWORD, 'ŞİFRE = "correct demo phrase"', Status.SUSPECTED),
    (Category.PASSWORD, f"Kayittaki parola: {PASSWORD_SAMPLE}; devam.", Status.SUSPECTED),
    (Category.PASSWORD, "Password policy: use 12 characters. secret", None),
    (Category.PASSWORD, "pwd: •••••••", Status.SUSPECTED),
    (Category.PASSWORD, "password: [redacted]", None),
    (Category.API_KEY, GITHUB_SAMPLE, Status.CANDIDATE),
    (Category.API_KEY, "ghp_" + "X" * 35, None),
    (Category.API_KEY, f'api token = "{API_SAMPLE}"', Status.SUSPECTED),
    (Category.API_KEY, f"Authorization: Bearer {API_SAMPLE}", Status.SUSPECTED),
    (Category.API_KEY, "Secret key: your_api_key", None),
    (Category.API_KEY, "The API token documentation was updated.", None),
    (Category.API_KEY, "AKIA" + "TESTNOTAREALKEY0", Status.CANDIDATE),
    (Category.API_KEY, f"api_key: {GITHUB_SAMPLE}", Status.CANDIDATE),
])
def test_category_status(category, text, expected):
    findings = [hit for hit in scan(block(text)).findings if hit.category == category]
    assert [hit.status for hit in findings] == ([] if expected is None else [expected])


def test_filled_password_field_covers_only_dots_without_masking_empty_field():
    label = block("Password:", (38, 211, 104, 25))
    marks = block("•••••••••", (156, 214, 68, 13))
    empty = block("Password:", (38, 505, 104, 25))
    hit, = scan(label, marks, empty).findings
    assert (hit.category, hit.status) == (Category.PASSWORD, Status.SUSPECTED)
    assert hit.source_bounds == marks.bounds
    assert not scan(empty, block("...", (156, 506, 22, 13))).findings


def test_coordinates_cover_entire_block_and_retain_original_character_offsets():
    recognized = block(f"  Form: {EMAIL_SAMPLE} hazır  ", (54, 42, 450, 20), 0.71)

    hit, = scan(recognized).findings

    assert hit.frame_id == 7
    assert hit.text == hit.value == EMAIL_SAMPLE
    source, = hit.sources
    assert source.block is recognized
    assert recognized.text[source.start:source.end] == EMAIL_SAMPLE
    assert hit.ocr_confidence == 0.71
    assert hit.source_bounds == (54, 42, 450, 20)
    assert hit.bounds == (42, 30, 474, 44)
    assert EMAIL_SAMPLE not in repr(hit)


def test_same_row_numeric_fragments_use_both_boxes_and_lower_confidence():
    first = block("123 456", (10, 40, 44, 15), 0.98)
    second = block("789 50", (62, 42, 40, 14), 0.62)

    hit, = scan(second, first, padding=4).findings

    assert (hit.category, hit.status, hit.value) == (Category.TCKN, Status.VERIFIED, TCKN_SAMPLE)
    assert [span.block for span in hit.sources] == [first, second]
    assert hit.source_bounds == (10, 40, 92, 16)
    assert hit.bounds == (6, 36, 100, 24)
    assert hit.ocr_confidence == 0.62


def test_adjacent_line_iban_is_merged_with_label_and_whole_boxes():
    first = block("IBAN: TR12 0000 00A1", (30, 20, 210, 18))
    second = block("2B34 56CD E789 01", (48, 42, 160, 18))

    hit, = scan(second, first).findings

    assert hit.value == IBAN_SAMPLE and hit.status is Status.VERIFIED
    assert [source.block for source in hit.sources] == [first, second]
    assert hit.label_sources[0].block is first
    assert hit.source_bounds == (30, 20, 210, 40)


def test_one_extra_ocr_digit_in_iban_is_masked_when_checksum_repair_is_unique():
    damaged = IBAN_SAMPLE[:20] + "0" + IBAN_SAMPLE[20:]
    source = block(damaged, (30, 20, 280, 22))
    hit, = scan(source).findings
    assert hit.category == Category.IBAN and hit.status is Status.SUSPECTED
    assert hit.value == IBAN_SAMPLE and hit.source_bounds == source.bounds


def test_tall_unrelated_ocr_box_does_not_split_a_verified_iban():
    first = block("IBAN: TR12 0000 00A1 2B34", (49, 286, 265, 26))
    second = block("56CD E789 01", (107, 309, 138, 28))
    noise = block("SyntheticOverlay", (525, 181, 238, 245))
    hit, = analyze_sensitive(7, OcrResult((first, second, noise)), (1280, 720)).findings
    assert hit.category == Category.IBAN and hit.status == Status.VERIFIED
    assert hit.value == IBAN_SAMPLE and [span.block for span in hit.sources] == [first, second]


def test_multiline_email_can_resume_after_at_without_a_space_in_value():
    first = block("demo.user+trial@", (20, 20, 180, 20))
    second = block("sample-domain.invalid", (20, 44, 220, 20))

    hit, = scan(first, second).findings

    assert hit.value == EMAIL_SAMPLE
    assert hit.source_bounds == (20, 20, 220, 44)


def test_multiline_phone_remaps_all_digit_groups():
    first = block("Tel: +90 (500) 000", (20, 20, 170, 20))
    second = block("00 31", (28, 44, 60, 20))

    hit, = scan(first, second).findings

    assert hit.value == PHONE_SAMPLE and hit.status is Status.CANDIDATE
    assert hit.source_bounds == (20, 20, 170, 44)


@pytest.mark.parametrize("position", [(93, 20, 180, 20), (25, 44, 180, 20)])
def test_label_and_value_in_separate_nearby_blocks(position):
    label = block("  Parola  ", (20, 20, 65, 20))
    value = block(PASSWORD_SAMPLE, position)

    hit, = scan(label, value).findings

    assert hit.status is Status.SUSPECTED and hit.value == PASSWORD_SAMPLE
    assert hit.label_sources[0].block is label
    assert label.text[hit.label_sources[0].start:hit.label_sources[0].end] == "Parola"
    assert hit.source_bounds == value.bounds


@pytest.mark.parametrize("position", [(400, 20, 180, 20), (30, 150, 180, 20), (400, 44, 180, 20)])
def test_distant_unrelated_blocks_are_not_merged(position):
    label = block("api_key:", (20, 20, 65, 20))

    assert not scan(label, block(API_SAMPLE, position)).findings


def test_duplicate_ocr_boxes_collapse_but_distinct_positions_survive():
    first = block(f"Kimlik No: {TCKN_SAMPLE}", (20, 20, 160, 20))
    duplicate = block(f"Kimlik No: {TCKN_SAMPLE}", (22, 21, 160, 20))
    second = block(f"Kimlik No: {TCKN_SAMPLE}", (20, 80, 160, 20))

    result = scan(first, duplicate, second)

    assert len(result.findings) == 2
    assert {hit.value for hit in result.findings} == {TCKN_SAMPLE}
    assert {hit.bounds[1] for hit in result.findings} == {8, 68}


def test_overlapping_copies_of_an_unlabelled_number_keep_best_ocr_block():
    first = block(TCKN_SAMPLE, (20, 20, 120, 20), 0.7)
    clear = block(TCKN_SAMPLE, (21, 20, 120, 20), 0.9)

    hit, = scan(first, clear).findings

    assert hit.sources[0].block is clear
    assert hit.value == TCKN_SAMPLE


def test_multiple_categories_and_no_checksum_requirement_for_risk_boxes():
    inputs = (block(f"Kart: {CARD_SAMPLE}", (10, 10, 300, 20)),
              block(f"Adres: {EMAIL_SAMPLE}", (10, 200, 300, 20)),
              block(f"Parola: {PASSWORD_SAMPLE}", (10, 300, 300, 20)))

    result = scan(*inputs)

    assert [(hit.category, hit.status) for hit in result.findings] == [
        (Category.CARD, Status.VERIFIED), (Category.EMAIL, Status.CANDIDATE),
        (Category.PASSWORD, Status.SUSPECTED),
    ]
    assert all(min(hit.bounds[2:]) > 0 for hit in result.findings)


def test_empty_clean_and_failed_ocr_are_distinct():
    assert scan(block("Safe note 2026")).findings == ()
    assert not scan().ocr_failed
    failure = scan(block(EMAIL_SAMPLE), error="prediction")
    assert failure.ocr_failed and failure.findings == ()


def test_padding_is_clipped_and_outside_detections_are_discarded():
    result = scan(block(EMAIL_SAMPLE, (-4, -2, 25, 12)), block(EMAIL_SAMPLE, (91, 84, 20, 16)),
                  block(EMAIL_SAMPLE, (120, 110, 20, 16)), size=(100, 90), padding=10)

    assert [hit.source_bounds for hit in result.findings] == [(0, 0, 21, 10), (91, 84, 9, 6)]
    assert [hit.bounds for hit in result.findings] == [(0, 0, 31, 20), (81, 74, 19, 16)]


def test_frame_id_prevents_reusing_previous_detections():
    previous = scan(block(EMAIL_SAMPLE), frame_id=18)
    current = scan(block(PASSWORD_SAMPLE), frame_id=19)

    assert len(previous.for_frame(18)) == 1
    assert previous.for_frame(19) == current.for_frame(18) == ()


def test_sensitive_preview_draws_safe_states_only_on_matching_frame(monkeypatch):
    font_labels, frames = [], []
    monkeypatch.setattr("preview.cv2.putText", lambda _, text, *args: font_labels.append(text))
    monkeypatch.setattr("preview.cv2.imshow", lambda _, image: frames.append(image))
    monkeypatch.setattr("preview.cv2.waitKey", lambda _: ord("q"))
    result = scan(block(f"Card: {CARD_SAMPLE}", (20, 25, 70, 15)),
                  block(f"Parola: {PASSWORD_SAMPLE}", (20, 65, 70, 15)),
                  block("TCKN: 12345678951", (20, 110, 70, 15)), size=(120, 150), padding=0)
    image = np.zeros((150, 120, 3), np.uint8)
    metrics = FrameMetrics(2, 1, 3, 25, 0, 0)
    monitor = {"width": 1200, "height": 800}

    assert not show_preview(image, [], metrics, monitor, sensitive=result, frame_id=8)
    assert not any("Hassas" in label for label in font_labels)
    assert not show_preview(image, [], metrics, monitor, sensitive=result, frame_id=7)

    assert "KART | Dogrulandi" in font_labels and "PAROLA | Supheli" in font_labels
    assert any(label.startswith("Hassas: 2 bolge") for label in font_labels)
    assert not any(value in label for label in font_labels for value in (CARD_SAMPLE, PASSWORD_SAMPLE, TCKN_SAMPLE))
    np.testing.assert_array_equal(frames[-1][76 + 25, 20], SENSITIVE_STYLES[Status.VERIFIED][0])
    np.testing.assert_array_equal(frames[-1][76 + 65, 20], SENSITIVE_STYLES[Status.SUSPECTED][0])
    assert not np.any(frames[-1][76 + 110, 20])
    assert not np.any(image)
