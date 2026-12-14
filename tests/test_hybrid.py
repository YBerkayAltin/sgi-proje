from concurrent.futures import Future
from dataclasses import replace

import cv2
import numpy as np
import pytest

from config import OcrConfig
from ocr import OcrResult
import ocr_worker
from regional import region_view, translate
from masking import MaskPolicy
from safe_frame import SafeFrameManager
from sensitive import analyze_sensitive
from sensitive_eval import block
from sensitive_rules import Category, find_matches
from smart_fields import find_fields
from test_motion import sample, shifted
from test_regional import CONFIG, SIZE, SOURCE, frame, submit
from visual_pii import CLASSES, VisualDetector, VisualHit, VisualResult, decode


def test_regional_ocr_and_visual_inference_receive_same_frame_at_required_sizes(monkeypatch):
    image = frame()
    scanned = []

    class OCR:
        config = OcrConfig(visual=True)

        def scan(self, raw, regions, *, prepared):
            assert raw is image and prepared
            scanned.append(regions)
            return OcrResult(regions=regions)

    class Visual:
        def scan(self, frame_id, raw):
            assert raw is image and raw.shape[1::-1] == SIZE
            return VisualResult(frame_id, SIZE)

    monkeypatch.setattr(ocr_worker, "_engine", OCR())
    monkeypatch.setattr(ocr_worker, "_visual", Visual())
    regions = ((20, 30, 40, 50),)
    reply, _ = ocr_worker._scan(7, image, regions, prepared=True)
    assert scanned == [regions] and reply.frame_id == reply.visual.frame_id == 7


def test_cpu_ocr_allows_initial_cuda_model_warmup_to_finish(monkeypatch):
    worker = ocr_worker.OcrWorker(OcrConfig(visual=True))
    monkeypatch.setattr(worker, "_dispatch", lambda *_: setattr(worker, "future", Future()))
    try:
        monkeypatch.setattr(ocr_worker, "perf_counter", lambda: 0.0)
        assert worker.submit(1, 0, frame())
        monkeypatch.setattr(ocr_worker, "perf_counter", lambda: 91.0)
        assert worker.poll(1, 91.0) is None and worker.busy
    finally:
        worker.close()


@pytest.mark.parametrize("problem", ["missing", "stale", "shape", "failed", "bounds"])
def test_hybrid_unions_two_sources_and_does_not_publish_incomplete_evidence(problem):
    manager = SafeFrameManager(SOURCE, visual=True)
    image = frame()
    email = block("fake@example.invalid", (46, 110, 139, 15))
    box = (88, 40, 100, 17)
    assert submit(manager, 1, image, (email,), visual=VisualResult(1, SIZE, (VisualHit(box, "secret", .9),)))
    assert not region_view(manager.output().image, box).any()
    assert not region_view(manager.output().image, email.bounds).any()
    bad = {"missing": None, "stale": VisualResult(1, SIZE), "shape": VisualResult(2, (300, 240)),
           "failed": VisualResult(2, SIZE, error="RuntimeError"),
           "bounds": VisualResult(2, SIZE, (VisualHit((-2, 20, 38, 12), "secret", .9),))}[problem]
    assert not submit(manager, 2, image, visual=bad)
    assert manager.output().frame_id == 1 and manager.output().failure == "Görsel tespit"


def test_hybrid_keeps_exactly_shifted_visual_box_even_if_model_misses_the_next_frame():
    manager = SafeFrameManager(SOURCE, regional=replace(CONFIG, motion=True), visual=True)
    image, texts = sample()
    box = texts[1].bounds
    assert submit(manager, 1, image, texts, visual=VisualResult(1, SIZE, (VisualHit(box, "secret", .9),)))
    move = (0, 34)
    moved = shifted(image, move)
    assert manager.plan(moved).shift == move
    assert submit(manager, 2, moved, visual=VisualResult(2, SIZE))
    assert not region_view(manager.output().image, translate(box, move)).any()


@pytest.mark.parametrize("text,score,width,extra_ink,expected_masks", [
    ("IBAN", .35, 75, False, 0),
    ("Ada Soyad", .35, 75, False, 1),
    ("IBAN", .75, 75, False, 0),
    ("IBAN:", .75, 110, True, 1),
])
def test_person_prediction_over_public_form_label_requires_clean_surroundings(
        text, score, width, extra_ink, expected_masks):
    image = frame()
    label = block(text, (50, 40, 100, 32))
    if extra_ink:
        image[48:56, 155:163] = 35
    detection = VisualHit((55, 45, width, 20), "private_person", score)
    manager = SafeFrameManager(SOURCE, visual=True)
    assert submit(manager, 1, image, (label,), visual=VisualResult(1, SIZE, (detection,)))
    assert manager.output().metrics.mask_count == expected_masks


@pytest.mark.parametrize(("text", "extra_ink", "expected_masks"), [
    ("Paylaşım provası", False, 0),
    ("Paylaşım provası", True, 1),
    ("sample-repository", False, 1),
    ("owner/sample", False, 1),
    ("inventory", False, 1),
])
def test_repo_prediction_over_heading_requires_prose_and_clean_surroundings(text, extra_ink, expected_masks):
    image = frame()
    title = block(text, (40, 40, 150, 24))
    image[49:57, 55:175:4] = 30
    if extra_ink:
        image[49:57, 212:271:4] = 35
    visual = VisualResult(1, SIZE, (VisualHit((34, 35, 270, 36), "private_repo", .75),))
    manager = SafeFrameManager(SOURCE, visual=True)
    assert submit(manager, 1, image, (title,), visual=visual)
    assert manager.output().metrics.mask_count == expected_masks


def test_false_visual_email_does_not_remask_a_proven_empty_region():
    records = []
    manager = SafeFrameManager(SOURCE, visual=True, diagnostic=lambda event, **data: records.append(data))
    clean = frame()
    image = clean.copy()
    bounds = (80, 100, 126, 18)
    image[104:113, 86:198:3] = 35
    assert submit(manager, 1, image, (block("test@example.invalid", bounds),), visual=VisualResult(1, SIZE))
    assert set(records[-1]["mask_origins"]) == {"ocr_or_cache"}
    assert "test@example.invalid" not in repr(records)
    result = VisualResult(2, SIZE, (VisualHit(bounds, "private_email", .9),))
    assert submit(manager, 2, clean, visual=result)
    assert manager.output().frame_id == 2
    assert not manager.approved.protected
    assert records[-1]["mask_count"] == 0
    np.testing.assert_array_equal(manager.output().image, clean)


@pytest.mark.parametrize("below,dark", [(False, False), (True, True)])
def test_smart_fields_mask_occupied_controls_but_leave_labels_and_empty_controls(below, dark):
    background, ink = (30, 233) if dark else (230, 28)
    image = np.full((240, 340, 3), background, np.uint8)
    label = block("Passphrase", (25, 100, 81, 18))
    x, y = (25, 130) if below else (118, 93)
    cv2.rectangle(image, (x, y), (x+160, y+31), (ink,)*3, 2)
    assert not tuple(find_fields(1, image, (label,)))
    for j in range(6):
        cv2.circle(image, (x+16+j*9, y+16), 2, (ink,)*3, -1)
    hits = tuple(find_fields(1, image, (label,)))
    assert len(hits) == 1 and hits[0].category == Category.PASSWORD
    manager = SafeFrameManager(SOURCE, smart_fields=True)
    assert submit(manager, 1, image, (label,))
    assert region_view(manager.output().image, label.bounds).all()
    assert not manager.output().image[y+16, x+16].any()
    clean = image.copy()
    clean[y+10:y+23, x+8:x+80] = background
    assert submit(manager, 2, clean, (label,))
    assert not manager.approved.protected
    np.testing.assert_array_equal(manager.output().image, clean)


def test_under_label_field_handles_padding_in_real_ocr_geometry():
    from stage13_replay import form

    scene = form("light")
    label = block("Passphrase", (85, 123, 133, 43))
    hits = tuple(find_fields(1, scene.pixels(), (label,)))
    assert len(hits) == 1 and hits[0].source_bounds[1] >= 158


def test_screenpipe_decode_scales_and_clips_without_treating_private_id_as_tckn():
    boxes = np.array([[[.05, .50, .20, .50], [.8, .5, .1, .1]]])
    logits = np.full((1, 2, 13), -10.0)
    logits[0, 0, 9] = 5
    logits[0, 1, 12] = 50  # no-object channel
    hit, = decode((boxes, logits), (400, 200))
    assert hit.bounds == (0, 50, 61, 100) and hit.label == "private_id"


def test_uppercase_ocr_error_in_a_separate_api_label_reuses_measured_geometry():
    label = block("APL KEY:", (51, 181, 75, 19))
    value = block("Synthetic-Edited-Eval7-Key-B2", (154, 180, 237, 21))
    result = analyze_sensitive(1, OcrResult((label, value)), (1920, 1080))
    hit, = result.findings
    assert hit.category == Category.API_KEY and hit.source_bounds == value.bounds


@pytest.mark.parametrize("text", ["APl_KEY: Demo-Synthetic-13", "AP1_KEY: Demo-Synthetic-13",
                                  "sk-proj-" + "FakeA1z9"*4,
                                  "eyJhbGciOiJIUzI1NiJ9.eyJzeW50aGV0aWMiOnRydWV9." + "fake"*5,
                                  "Authorization: Bearer demo-synthetic-13-token",
                                  "github_pat_" + "F"*82, "AKIA" + "A"*16])
def test_stage13_recognizes_synthetic_token_formats(text):
    assert any(m.category == Category.API_KEY for m in find_matches(text, {len(text)}))


@pytest.mark.parametrize("text", ["Product code: sk-item-505051234", "Reference: REF0088124",
                                  "SHA256 " + "abc01234"*8, "eyJinvalid.eyJtestdata." + "fake"*5])
def test_stage13_does_not_mask_ordinary_codes_or_an_invalid_jwt_header(text):
    assert not any(m.category == Category.API_KEY for m in find_matches(text, {len(text)}))


@pytest.mark.parametrize(("name", "visual_class", "second_iban", "expected"), [
    ("Örnek Bankası", "private_person", True, 2),
    ("Örnekbank", "private_company", True, 2),
    ("EUR", "private_person", True, 2),
    ("Döviz Hesap Bilgileri", "private_person", True, 2),
    ("Örnek Bankası", "private_person", False, 2),
    ("Ada Soyad", "private_person", True, 3),
    ("Örnek Bankası", "secret", True, 3),
])
def test_visual_does_not_mask_public_labels_in_verified_account_table(name, visual_class, second_iban, expected):
    manager = SafeFrameManager(SOURCE, visual=True)
    label = block(name, (16, 42 if name.startswith("Döviz") else 80, 100, 20))
    primary = block("TR12 0000 00A1 2B34 56CD E789 01", (140, 80, 180, 19))
    secondary = block("TR95 9999 90X1 2345 6789 0123 45", (140, 124, 180, 19))
    result = VisualResult(1, SIZE, (VisualHit(label.bounds, visual_class, .75),))
    texts = (label, primary, secondary) if second_iban else (label, primary)
    assert submit(manager, 1, frame(), texts, visual=result)
    assert manager.output().metrics.mask_count == expected
    assert not region_view(manager.output().image, primary.bounds).any()


def test_visual_box_for_same_iban_keeps_its_extent_without_a_separate_guard():
    manager = SafeFrameManager(SOURCE, MaskPolicy(padding=0), visual=True)
    first = block("TR12 0000 00A1 2B34 56CD E789 01", (140, 80, 180, 19))
    second = block("TR95 9999 90X1 2345 6789 0123 45", (140, 118, 180, 19))
    box = (141, 77, 179, 22)
    result = VisualResult(1, SIZE, (VisualHit(box, "private_id", .8),))
    assert submit(manager, 1, frame(), (first, second), visual=result)
    assert manager.output().metrics.mask_count == 2
    assert len(manager.approved.protected) == 2
    assert not region_view(manager.output().image, box).any()


def test_same_visual_input_uses_current_frame_id_without_running_model_again():
    class Model:
        calls = 0

        def run(self, *_):
            self.calls += 1
            return (np.zeros((1, 0, 4), dtype=np.float32),
                    np.zeros((1, 0, len(CLASSES) + 1), dtype=np.float32))

    detector = VisualDetector.__new__(VisualDetector)
    detector.session = Model()
    detector.input_name = "image"
    detector._last_input = None
    image = frame()
    assert not detector.scan(1, image).reused
    repeated = detector.scan(2, image.copy())
    assert repeated.reused and repeated.frame_id == 2
    changed = image.copy()
    changed[40:60, 40:60] = 0
    assert not detector.scan(3, changed).reused
    assert detector.session.calls == 2


def test_context_retry_reuses_only_an_identical_full_result_and_keeps_periodic_ocr(monkeypatch):
    images = []

    class Engine:
        config = OcrConfig()

        def scan(self, raw, regions, **_):
            images.append(regions)
            return OcrResult(regions=regions, elapsed_ms=10)

    monkeypatch.setattr(ocr_worker, "_engine", Engine())
    monkeypatch.setattr(ocr_worker, "_last_full", None)
    image = frame()
    evidence = ((15, 10, 90, 35),)
    ocr_worker._scan(1, image, None)
    retry, _ = ocr_worker._scan(2, image.copy(), None, evidence=evidence)
    assert images == [None, evidence]
    assert retry.evidence_ms == 10 and retry.evidence_regions == evidence
    ocr_worker._scan(3, image, None)
    changed = image.copy()
    changed[12:20, 18:28] = 0
    ocr_worker._scan(4, changed, None, evidence=evidence)
    assert images[-3:] == [None, None, evidence]


def test_visual_category_filter_preserves_ocr_and_reports_only_painted_masks():
    manager = SafeFrameManager(SOURCE, MaskPolicy(visual_categories=frozenset({"secret"})), visual=True)
    email = block("fake@example.invalid", (46, 110, 139, 15))
    person = (44, 35, 88, 18)
    secret = (185, 40, 70, 16)
    visual = VisualResult(1, SIZE, (VisualHit(person, "private_person", .8), VisualHit(secret, "secret", .9)))
    assert submit(manager, 1, frame(), (email,), visual=visual)
    output = manager.output()
    assert region_view(output.image, person).all()
    assert not region_view(output.image, email.bounds).any()
    assert not region_view(output.image, secret).any()
    assert {(detail.category, detail.origin) for detail in output.masks} == {
        (Category.EMAIL, "ocr_or_cache"), ("visual:secret", "visual_model"),
    }
    assert "fake@example.invalid" not in repr(output.masks)


@pytest.mark.parametrize("unrecognized_content", [False, True])
def test_smart_field_uses_precise_ocr_mask_only_when_remaining_interior_is_blank(unrecognized_content):
    image = np.full((240, 340, 3), 230, np.uint8)
    label = block("IBAN:", (20, 95, 52, 17))
    value = block("TR12 0000 00A1 2B34 56CD E789 01", (112, 96, 163, 17))
    cv2.rectangle(image, (92, 88), (322, 120), (28,)*3, 1)
    for x in range(115, 269, 6):
        image[100:109, x:x+2] = 28
    if unrecognized_content:
        for x in range(300, 316, 6):
            image[100:109, x:x+2] = 28
    manager = SafeFrameManager(SOURCE, MaskPolicy(padding=0), smart_fields=True)
    assert submit(manager, 1, image, (label, value))
    output = manager.output()
    assert not region_view(output.image, value.bounds).any()
    assert any(detail.origin == "input_field" for detail in output.masks) is unrecognized_content
    assert np.all(output.image[105, 286] == (0 if unrecognized_content else 230))


@pytest.mark.parametrize("nearby_ink", [False, True])
def test_visual_email_requires_empty_background_including_its_edges(nearby_ink):
    image = frame()
    bounds = (78, 100, 130, 18)
    image[:] = np.linspace(96, 204, image.shape[1], dtype=np.uint8)[None, :, None]
    if nearby_ink:
        image[105:112, 77] = 30
    result = VisualResult(1, SIZE, (VisualHit(bounds, "private_email", .9),))
    manager = SafeFrameManager(SOURCE, visual=True)
    assert submit(manager, 1, image, (), visual=result)
    assert manager.output().metrics.mask_count == int(nearby_ink)


@pytest.mark.parametrize("ocr_found_email", [False, True])
def test_real_email_stays_masked_with_or_without_ocr_result(ocr_found_email):
    image = frame()
    bounds = (78, 100, 155, 18)
    image[105:113, 83:224:4] = 38
    texts = (block("contact@example.invalid", bounds),) if ocr_found_email else ()
    visual = VisualResult(1, SIZE, () if ocr_found_email else (VisualHit(bounds, "private_email", .9),))
    manager = SafeFrameManager(SOURCE, visual=True)
    assert submit(manager, 1, image, texts, visual=visual)
    assert not region_view(manager.output().image, bounds).any()
    assert manager.output().masks[0].origin == ("ocr_or_cache" if ocr_found_email else "visual_model")
