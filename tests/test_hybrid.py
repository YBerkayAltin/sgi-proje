from concurrent.futures import Future
from dataclasses import replace

import cv2
import numpy as np
import pytest

from config import OcrConfig
from ocr import OcrResult
import ocr_worker
from regional import region_view, translate
from safe_frame import SafeFrameManager
from sensitive import analyze_sensitive
from sensitive_eval import block
from sensitive_rules import Category, find_matches
from smart_fields import find_fields
from test_motion import sample, shifted
from test_regional import CONFIG, SIZE, SOURCE, frame, submit
from visual_pii import VisualHit, VisualResult, decode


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


def test_fresh_visual_hit_remasks_the_region_after_ocr_value_is_erased():
    manager = SafeFrameManager(SOURCE, visual=True)
    clean = frame()
    image = clean.copy()
    bounds = (80, 100, 126, 18)
    image[104:113, 86:198:3] = 35
    assert submit(manager, 1, image, (block("test@example.invalid", bounds),), visual=VisualResult(1, SIZE))
    result = VisualResult(2, SIZE, (VisualHit(bounds, "private_email", .9),))
    assert submit(manager, 2, clean, visual=result)
    assert manager.approved.protected[0].basis == "visual-model"
    assert not region_view(manager.output().image, bounds).any()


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
