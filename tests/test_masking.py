from dataclasses import replace

import numpy as np
import pytest

from masking import (
    DEFAULT_MASKED_STATUSES,
    MaskPolicy,
    apply_pixel_mask,
    boxes_to_mask,
    compose_privacy_mask,
    dilate_mask,
    mask_frame,
    require_mask,
)
from sensitive import SensitiveFinding, SensitiveResult, SourceSpan
from sensitive_eval import block
from sensitive_rules import Category, Status
from visual_yolo import SCREEN_YOLO_DEFAULTS


SIZE = (80, 60)


def finding(bounds, status=Status.VERIFIED, *, frame_id=1, sources=()):
    return SensitiveFinding(frame_id, Category.CARD, status, "synthetic", "sample", "sample", sources, (),
                            0.99, bounds, bounds)


def pixels(value=173, size=SIZE):
    return np.full((size[1], size[0], 3), value, np.uint8)


def apply(*hits, padding=0, statuses=DEFAULT_MASKED_STATUSES, image=None):
    image = pixels() if image is None else image
    return mask_frame(image, SensitiveResult(1, hits, 0.0), SIZE, MaskPolicy(statuses, padding))


def test_masks_single_box_completely_and_preserves_source_and_outside_pixels():
    original = pixels()
    output = apply(finding((10, 7, 11, 9)), image=original)
    expected = original.copy()
    expected[7:16, 10:21] = 0

    assert output.count == 1 and output.elapsed_ms >= 0
    np.testing.assert_array_equal(output.image, expected)
    assert np.all(original == 173)
    assert not np.shares_memory(original, output.image)


def test_multiple_disjoint_boxes_leave_the_gap_untouched():
    output = apply(finding((4, 3, 5, 5)), finding((50, 41, 7, 8)))

    assert output.count == 2
    assert not np.any(output.image[3:8, 4:9])
    assert not np.any(output.image[41:49, 50:57])
    assert np.all(output.image[20:30, 20:30] == 173)


def test_overlapping_boxes_cover_the_union_and_leave_unrelated_corners():
    output = apply(finding((3, 3, 15, 10)), finding((31, 6, 10, 9)), finding((16, 5, 18, 8)))

    assert output.count == 1
    expected = pixels()
    expected[3:13, 3:18] = 0
    expected[6:15, 31:41] = 0
    expected[5:13, 16:34] = 0
    np.testing.assert_array_equal(output.image, expected)


def test_masks_clipped_boundaries_after_padding():
    output = apply(finding((-4, -2, 7, 7)), finding((74, 57, 9, 9)), padding=3)

    assert output.count == 2
    assert not np.any(output.image[:8, :6])
    assert not np.any(output.image[54:, 71:])
    assert np.all(output.image[8, :6] == 173)
    assert np.all(output.image[54:, 70] == 173)


@pytest.mark.parametrize(("height", "shift_x", "shift_y", "fully_covered"), [
    (8, 4, 3, True), (16, 9, 8, True), (23, 13, 8, False),
])
def test_default_margin_covers_observed_shift_but_larger_shift_can_need_more_margin(height, shift_x, shift_y, fully_covered):
    true_x, true_y = 14, 12
    observed = (true_x + shift_x, true_y + shift_y, 20, height)
    output = apply(finding(observed), padding=MaskPolicy().padding)
    larger = apply(finding(observed), padding=max(shift_x, shift_y))

    assert bool(np.all(output.image[true_y:true_y + height, true_x:true_x + 20] == 0)) is fully_covered
    assert np.all(larger.image[true_y:true_y + height, true_x:true_x + 20] == 0)


@pytest.mark.parametrize(("status", "expected"), [
    (Status.VERIFIED, 1), (Status.CANDIDATE, 1), (Status.SUSPECTED, 1), (Status.INVALID, 0),
])
def test_default_policy_uses_detection_status(status, expected):
    output = apply(finding((12, 9, 5, 5), status))

    assert output.count == expected
    assert np.all(output.image[9:14, 12:17] == (0 if expected else 173))


def test_invalid_candidates_can_be_explicitly_masked():
    output = apply(finding((12, 9, 5, 5), Status.INVALID), statuses=DEFAULT_MASKED_STATUSES | {Status.INVALID})

    assert output.count == 1
    assert not np.any(output.image[9:14, 12:17])


def test_sources_expand_mask_even_when_the_summary_box_is_too_small():
    sources = (SourceSpan(block("demo", (12, 10, 24, 6)), 0, 4),
               SourceSpan(block("two", (24, 20, 17, 7)), 0, 3))
    output = apply(finding((12, 10, 8, 6), Status.SUSPECTED, sources=sources), padding=2)

    assert output.count == 1
    assert not np.any(output.image[8:29, 10:43])
    assert np.all(output.image[29, :43] == 173)


@pytest.mark.parametrize("bounds", [(1, 1, 0, 4), (1, 1, 4, -2), (82, 1, 4, 4), (1.5, 0, 4, 4), ()])
def test_invalid_selected_coordinates_fail_before_publishing(bounds):
    original = pixels()
    with pytest.raises((ValueError, TypeError)):
        apply(finding(bounds), image=original)
    assert np.all(original == 173)


def test_wrong_size_or_frame_identity_cannot_be_masked():
    with pytest.raises(ValueError):
        apply(finding((0, 0, 5, 5), frame_id=2))
    with pytest.raises(ValueError):
        apply(finding((0, 0, 5, 5)), image=pixels(size=(40, 40)))


def test_boxes_to_mask_and_dilate_mask_and_require_mask():
    mask = boxes_to_mask([(10, 8, 12, 6), (40, 20, 5, 10)], SIZE)
    assert mask.dtype == np.bool_ and mask.shape == (SIZE[1], SIZE[0])
    assert int(np.count_nonzero(mask)) == 12 * 6 + 5 * 10
    assert require_mask(mask, SIZE) is mask

    unchanged = dilate_mask(mask, 0)
    assert np.array_equal(unchanged, mask) and not np.shares_memory(unchanged, mask)

    grown = dilate_mask(mask, 3)
    assert np.all(grown[mask]) and np.count_nonzero(grown) > np.count_nonzero(mask)
    assert grown[5, 15] and grown[16, 15]

    with pytest.raises(ValueError):
        require_mask(mask.astype(np.uint8), SIZE)
    with pytest.raises(ValueError):
        require_mask(mask, (40, 40))
    with pytest.raises(ValueError):
        dilate_mask(mask, -1)


def test_compose_privacy_mask_enforces_priority_over_allowlist():
    size = (64, 48)
    bystander = boxes_to_mask([(2, 2, 16, 20)], size)
    speaker = boxes_to_mask([(10, 6, 26, 30)], size)
    card = boxes_to_mask([(18, 18, 10, 8)], size)
    phone = boxes_to_mask([(22, 20, 8, 12)], size)

    composed = compose_privacy_mask(
        [bystander, speaker],
        allow_mask=speaker,
        priority_areas=[card, phone],
        size=size,
    )
    # Bystander outside speaker is masked.
    assert np.all(composed[2:22, 2:10])
    # Speaker alone is unmasked except where overlapping priority items sit.
    assert not np.any(composed[6:16, 12:30])
    assert np.all(composed[18:26, 18:28])
    assert np.all(composed[20:32, 22:30])


@pytest.mark.parametrize("style", ["solid", "blur", "pixelate"])
def test_apply_pixel_mask_styles_seal_output_and_protect_interior(style):
    rng = np.random.default_rng(11)
    raw = rng.integers(20, 235, (60, 80, 3), dtype=np.uint8)
    raw_copy = raw.copy()
    mask = boxes_to_mask([(20, 15, 24, 18)], SIZE)

    out = apply_pixel_mask(raw, mask, style=style, dilation=2, feather=3, blur_ksize=15, pixel_size=6)
    assert not out.flags.writeable
    assert not np.shares_memory(out, raw)
    np.testing.assert_array_equal(raw, raw_copy)

    # Far outside margin remains bit-exact to raw input.
    np.testing.assert_array_equal(out[:4, :10], raw[:4, :10])

    if style == "solid":
        assert not np.any(out[15:33, 20:44])
    else:
        # Outward-only feathering: core masked pixels match full-frame style with zero raw blend-back.
        full_obscured = apply_pixel_mask(raw, mask, style=style, dilation=2, feather=0, blur_ksize=15, pixel_size=6)
        np.testing.assert_array_equal(out[15:33, 20:44], full_obscured[15:33, 20:44])
        assert not np.array_equal(out[15:33, 20:44], raw[15:33, 20:44])


def test_apply_pixel_mask_validates_inputs_and_handles_empty_mask():
    raw = pixels()
    empty = np.zeros((SIZE[1], SIZE[0]), dtype=bool)
    unchanged = apply_pixel_mask(raw, empty, style="blur")
    assert not unchanged.flags.writeable and not np.shares_memory(unchanged, raw)
    np.testing.assert_array_equal(unchanged, raw)

    with pytest.raises(ValueError):
        apply_pixel_mask(raw, empty, style="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        apply_pixel_mask(raw, empty, blur_ksize=10)
    with pytest.raises(ValueError):
        apply_pixel_mask(raw, empty, pixel_size=1)
    with pytest.raises(ValueError):
        apply_pixel_mask(raw, empty, dilation=-1)
    with pytest.raises(ValueError):
        apply_pixel_mask(raw, empty, feather=-1)
    raw_ro = raw.copy()
    raw_ro.setflags(write=False)
    with pytest.raises(ValueError):
        apply_pixel_mask(raw_ro, empty, owned=True)


def test_mask_policy_accepts_and_filters_yolo_categories():
    default_policy = MaskPolicy()
    assert default_policy.yolo_categories == SCREEN_YOLO_DEFAULTS

    custom_policy = MaskPolicy(yolo_categories=frozenset({"person", "screen"}))
    assert custom_policy.yolo_categories == frozenset({"person", "screen"})

    policy = MaskPolicy(yolo_categories=frozenset({"qr_code", "credit_card"}))
    qr_hit = finding((10, 10, 12, 12))
    qr_hit = replace(qr_hit, category="yolo:qr_code", status=Status.CANDIDATE)
    face_hit = replace(qr_hit, category="yolo:face")
    assert policy.accepts(qr_hit)
    assert not policy.accepts(face_hit)

    with pytest.raises(ValueError):
        MaskPolicy(yolo_categories=frozenset({"unknown_class"}))
