from dataclasses import replace

import numpy as np
import pytest

from regional import RegionalConfig, contains, motion_candidate, region_view, scroll_preview, translate
from safe_frame import FrameState, SafeFrameManager
from sensitive_eval import block
from sensitive_rules import Category
from test_regional import CONFIG, SIZE, SOURCE, frame, submit


def sample():
    image = frame()
    texts = (block("IBAN: TR12 0000 00A1 2B34 56CD E789 01", (84, 70, 142, 19)),
             block("Araştırma örneği", (60, 119, 82, 14)),
             block("İşlem ayrıntıları", (126, 168, 94, 15)))
    rng = np.random.default_rng(1201)
    for text in texts:
        view = region_view(image, text.bounds)
        view[:] = rng.integers(20, 245, view.shape, dtype=np.uint8)
    return image, texts


def shifted(image, shift):
    dx, dy = shift
    width, height = SIZE
    target = max(dx, 0), max(dy, 0), width - abs(dx), height - abs(dy)
    result = frame()
    region_view(result, target)[:] = region_view(image, translate(target, (-dx, -dy)))
    return result


def test_interim_scroll_moves_only_previously_masked_pixels_and_hides_new_content():
    image, texts = sample()
    masked = image.copy()
    region_view(masked, texts[0].bounds)[:] = 0
    shift = (0, 24)
    incoming = shifted(image, shift)
    incoming[:24] = (217, 19, 231)
    preview = scroll_preview(image, masked, incoming, texts, shift)
    assert preview is not None and not preview.flags.writeable
    np.testing.assert_array_equal(preview[:24], masked[:24])
    assert not region_view(preview, translate(texts[0].bounds, shift)).any()
    np.testing.assert_array_equal(region_view(preview, translate(texts[1].bounds, shift)),
                                  region_view(image, texts[1].bounds))
    assert scroll_preview(image, masked, np.full_like(image, 253), texts) is None


@pytest.mark.parametrize("shift", [(0, 34), (0, -23), (27, 0), (-25, 0)])
def test_motion_reuses_iban_and_reads_new_visible_password(shift):
    screen = SafeFrameManager(SOURCE, regional=replace(CONFIG, motion=True))
    image, texts = sample()
    assert submit(screen, 1, image, texts)
    moved = shifted(image, shift)
    dx, dy = shift
    # Place new content inside the revealed strip, away from artificial crop boundaries.
    password = block("Password: Synthetic-Stage12!", (60 if dy else (2 if dx > 0 else 319),
                     (6 if dy > 0 else 225) if dy else 68, 130 if dy else 16, 10))
    region_view(moved, password.bounds)[:] = (2, 50, 0)
    plan = screen.plan(moved)
    assert plan.shift == shift and plan.reason == "motion"
    assert any(contains(roi, password.bounds) for roi in plan.regions)
    assert all(not contains(roi, translate(texts[0].bounds, shift)) for roi in plan.regions)
    assert submit(screen, 2, moved, (password,), plan=plan)
    approved = screen.approved
    assert {hit.category for hit in approved.protected} == {Category.IBAN, Category.PASSWORD}
    assert not region_view(approved.image, translate(texts[0].bounds, shift)).any()
    assert not region_view(approved.image, password.bounds).any()
    assert approved.metrics.ocr_pixels < SIZE[0] * SIZE[1] // 2 and approved.metrics.reused_pixels


def test_changed_pixels_outside_motion_regions_hold_previous_approval():
    screen = SafeFrameManager(SOURCE, regional=replace(CONFIG, motion=True))
    image, texts = sample()
    assert submit(screen, 1, image, texts)
    moved = shifted(image, (0, 34))
    plan = screen.plan(moved)
    assert plan.shift
    moved[160, 100] = (30, 90, 180)
    assert not submit(screen, 2, moved, plan=plan)
    assert screen.output().state == FrameState.STALE and screen.output().frame_id == 1
    assert screen.plan(moved).reason == "recovery"


def test_changed_text_and_clipped_prior_iban_return_to_normal_planner():
    screen = SafeFrameManager(SOURCE, regional=replace(CONFIG, motion=True))
    image, texts = sample()
    assert submit(screen, 1, image, texts)
    edited = shifted(image, (0, 34))
    edited[115, 110] = (30, 90, 180)
    assert screen.plan(edited).shift is None
    clipped = shifted(image, (0, -77))
    assert screen.plan(clipped).shift is None


def test_repeated_anchors_and_motion_failure_fall_back(monkeypatch):
    image, texts = sample()
    moved = shifted(image, (0, 34))
    for text in texts:
        region_view(moved, translate(text.bounds, (0, -30)))[:] = region_view(image, text.bounds)
    assert motion_candidate(image, moved, texts) is None

    screen = SafeFrameManager(SOURCE, regional=replace(CONFIG, motion=True))
    assert submit(screen, 1, image, texts)
    def failed(*_):
        raise ValueError("synthetic motion failure")
    monkeypatch.setattr("safe_frame.motion_candidate", failed)
    assert screen.plan(moved).shift is None
    screen.change_source(replace(SOURCE, monitor="other"))
    assert screen.plan(moved).reason == "initial" and screen.approved is None


@pytest.mark.parametrize("pixel_changed", [False, True])
def test_full_scan_clears_old_scroll_hold_only_with_exact_incoming_coverage(pixel_changed):
    image, texts = sample()
    rng = np.random.default_rng(1515)
    image[41:56, 84:226] = rng.integers(20, 245, (15, 142, 3), dtype=np.uint8)
    screen = SafeFrameManager(SOURCE, regional=CONFIG, allow_unverified_guards=True)
    assert submit(screen, 1, image, texts, plan=screen.plan(image))
    shift = (0, 25)
    moved = shifted(image, shift)
    if pixel_changed:
        moved[72, 95] = (0, 0, 255)
    moved_texts = tuple(block(text.text, translate(text.bounds, shift)) for text in texts)
    plan = replace(screen.plan(moved), regions=None)
    assert submit(screen, 2, moved, moved_texts, plan=plan)
    assert screen.output().frame_id == 2
    assert not region_view(screen.output().image, moved_texts[0].bounds).any()
    if pixel_changed:
        assert screen.approved.coverage_anchors
        assert not region_view(screen.output().image, texts[0].bounds).any()
    else:
        assert not screen.approved.coverage_anchors


@pytest.mark.parametrize("incoming_changed", [False, True])
@pytest.mark.parametrize("distance", [8, 25])
def test_full_scroll_releases_old_iban_only_when_incoming_pixels_were_visible(incoming_changed, distance):
    from masking import MaskPolicy
    from regional import Plan

    screen = SafeFrameManager(SOURCE, policy=MaskPolicy(padding=0), regional=CONFIG, allow_unverified_guards=True)
    image, texts = sample()
    shift = (0, distance)
    old = texts[0]
    rng = np.random.default_rng(1515)
    region_view(image, translate(old.bounds, (0, -distance)))[:] = rng.integers(20, 245, (19, 142, 3), dtype=np.uint8)
    assert submit(screen, 1, image, texts)
    moved = shifted(image, shift)
    moved_texts = tuple(block(item.text, translate(item.bounds, shift)) for item in texts)
    moved[72 + distance, 95] = (0, 0, 255)  # Current mask covers this changed pixel.
    if incoming_changed:
        moved[72, 95] = (0, 0, 255)
    assert submit(screen, 2, moved, moved_texts, plan=Plan(None, "full"))
    output = screen.output()
    assert not region_view(output.image, moved_texts[0].bounds).any()
    assert bool(screen.approved.coverage_anchors) == incoming_changed
    if not incoming_changed:
        assert output.metrics.mask_count == 1
        x, y, w, h = old.bounds
        exposed = (x, y, w, min(h, distance))
        np.testing.assert_array_equal(region_view(output.image, exposed), region_view(moved, exposed))
