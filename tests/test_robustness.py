from time import perf_counter

import numpy as np
import pytest

from masking import MaskPolicy
from ocr import OcrResult, OcrWord
from ocr_worker import Scan
from regional import Plan, RegionalConfig, contains, region_view
from robustness import VALUES
from safe_frame import CaptureSource, SafeFrameManager, _recognized_replacement
from sensitive import analyze_sensitive
from sensitive_eval import block
from sensitive_rules import Category, Status, valid_iban


def setup(size=(760, 410), *, padding=12, context=48, allow_unverified_guards=True):
    bounds = (0, 0, *size)
    frame = np.full((size[1], size[0], 3), 226, np.uint8)
    return SafeFrameManager(CaptureSource("synthetic", bounds, bounds), MaskPolicy(padding=padding),
                            regional=RegionalConfig(context=context),
                            allow_unverified_guards=allow_unverified_guards), frame


def submit(manager, frame, ident, texts, *, plan=None, evidence_texts=()):
    plan = manager.plan(frame) if plan is None else plan
    assert manager.queue(ident, perf_counter(), plan=plan) and manager.begin(ident)
    regions = plan.regions or ((0, 0, frame.shape[1], frame.shape[0]),)
    result = OcrResult(tuple(texts), regions=regions, input_sizes=tuple((w, h) for _, _, w, h in regions))
    return manager.complete(Scan(ident, frame, plan.regions is not None, result, None, evidence_texts=evidence_texts))


@pytest.mark.parametrize(("category", "text"), [
    (Category.TCKN, "TCKN: I23 456 789 5O"),
    (Category.TCKN, "TCKN: l23 456 789 5O"),
    (Category.TCKN, "TCKN: 123 456 7B9 S0"),
    (Category.CARD, "Card: 5S55 5555 5555 4444"),
])
def test_confusable_digits_recover_only_a_checksummed_labeled_value(category, text):
    manager, image = setup()
    bounds = (35, 44, 200, 16)
    item = block(text, bounds)
    finding, = analyze_sensitive(1, OcrResult((item,)), (760, 410)).findings
    assert finding.category == category and finding.status == Status.SUSPECTED
    assert finding.sources[0].block is item
    assert submit(manager, image, 1, (item,))
    assert not np.any(region_view(manager.output().image, bounds))


@pytest.mark.parametrize("text", [
    "Serial number: 4242 4242 4242 4242", "Seri numarası: 4242 4242 4242 4242",
    "Product code: 05000000031", "Ürün kodu: 05000000031", "Ürūn kodu: 05000000031", "Part l23 456 789 5O",
    "TCKN: I23 456 789 5I", "TCKN: I23 4S6 7B9 5O", "TCKN: 123 456 789 51",
    "Telefon: O500 000 00 31",
])
def test_non_sensitive_or_unverified_shapes_do_not_create_a_mask(text):
    manager, frame = setup()
    assert submit(manager, frame, 1, (block(text, (35, 44, 300, 16)),))
    np.testing.assert_array_equal(manager.output().image, frame)


def test_three_line_verified_iban_uses_a_separate_label_and_all_lines():
    manager, frame = setup()
    label = block("IBAN:", (28, 125, 53, 20))
    parts = (block("TR12 0000 00A1", (90, 125, 158, 20)),
             block("2B34 56CD", (90, 150, 107, 20)), block("E789 01", (90, 175, 73, 20)))
    label_and_parts = (label, *parts)
    assert submit(manager, frame, 1, label_and_parts)
    assert all(not np.any(region_view(manager.output().image, item.bounds)) for item in parts)

    manager, frame = setup()
    wrong_column = block("E789 01", (198, 175, 73, 20))
    assert submit(manager, frame, 1, (label, *parts[:2], wrong_column))
    assert np.all(region_view(manager.output().image, wrong_column.bounds) == 226)


@pytest.mark.parametrize(("size", "truth", "ocr", "covered"), [
    ((760, 410), (1, 1, 130, 20), (-3, -2, 123, 18), True),
    ((760, 410), (600, 385, 158, 23), (590, 377, 177, 40), True),
    ((1140, 615), (90, 150, 168, 30), (103, 164, 140, 17), False),
])
def test_padding_uses_frame_pixels_and_is_clipped_at_both_screen_edges(size, truth, ocr, covered):
    manager, frame = setup(size)
    assert submit(manager, frame, 1, (block("Parola: SyntheticPass-A19!", ocr),))
    output = manager.output().image
    assert (not np.any(region_view(output, truth))) == covered
    assert output.shape == frame.shape and np.any(output)


def test_successful_but_incomplete_ocr_can_leave_two_sensitive_values_visible():
    manager, image = setup()
    missed = (20, 40, 140, 20)
    corrupted = (20, 95, 220, 20)
    image[40:60, 20:160, 0] = 41
    image[95:115, 20:240, 0] = 92
    assert submit(manager, image, 1, (block("IBAN: TR13 0000 00A1 2B34 56CD E789 01", corrupted),))
    output = manager.output()
    assert output.metrics.mask_count == 0
    for bounds in (missed, corrupted):
        np.testing.assert_array_equal(region_view(output.image, bounds), region_view(image, bounds))


@pytest.mark.parametrize(("category", "label", "value", "status"), VALUES)
def test_full_scan_protects_known_values_until_their_pixels_are_erased(category, label, value, status):
    manager, original = setup()
    manager.regional = RegionalConfig(enabled=False)
    bounds = (55, 75, 220, 20)
    original[81:88, 66:195:3] = 41
    hit = block(label + value, bounds)
    detected, = analyze_sensitive(1, OcrResult((hit,)), manager.source.size).findings
    assert (detected.category, detected.status) == (category, status)
    assert submit(manager, original, 1, (hit,))

    same_pixels = original.copy()
    same_pixels[200, 200] = 37
    assert submit(manager, same_pixels, 2, ())  # OCR completely misses the identical value.
    carried = manager.output()
    assert not np.any(region_view(carried.image, bounds))
    assert np.all(carried.image[200, 200] == 37)

    partial = same_pixels.copy()
    partial[81:88, 66:120] = 226
    assert not submit(manager, partial, 3, ())
    assert manager.approved.frame_id == carried.frame_id
    assert manager.output().image is manager.approved.image

    erased = partial.copy()
    erased[75:95, 55:275] = 226
    assert submit(manager, erased, 4, ())
    assert manager.output().metrics.mask_count == 0
    np.testing.assert_array_equal(manager.output().image, erased)


@pytest.mark.parametrize("change", ["none", "outside", "inside_mask"])
def test_unchanged_sensitive_pixels_keep_the_previous_mask_when_ocr_box_jitters(change):
    manager, image = setup(padding=0)
    manager.regional = RegionalConfig(enabled=False)
    image[85:94, 96:170:3] = 34
    first = (90, 80, 95, 20)
    jittered = (94, 78, 100, 24)
    text = "Parola: SyntheticPass-A19!"
    assert submit(manager, image, 1, (block(text, first),))
    previous = manager.output().image.copy()

    next_frame = image.copy()
    if change == "outside":
        next_frame[220, 300] = 42
        previous[220, 300] = 42
    elif change == "inside_mask":
        next_frame[90:96, 178] = 42  # A blinking caret stays behind the approved mask.
    assert submit(manager, next_frame, 2, (block(text, jittered),))
    np.testing.assert_array_equal(manager.output().image, previous)


def test_changed_pixels_in_jittered_ocr_area_do_not_reuse_old_mask():
    manager, image = setup(padding=0)
    manager.regional = RegionalConfig(enabled=False)
    text = "Parola: SyntheticPass-A19!"
    first = (90, 80, 95, 20)
    jittered = (94, 78, 100, 24)
    assert submit(manager, image, 1, (block(text, first),))
    changed = image.copy()
    changed[79, 190] = 34

    assert submit(manager, changed, 2, (block(text, jittered),))
    assert not np.any(region_view(manager.output().image, jittered))


def test_regional_scan_cannot_release_partially_visible_known_password():
    manager, before = setup()
    box = (60, 110, 160, 20)
    before[115:124, 68:200:2] = 45
    assert submit(manager, before, 1, (block("Parola: SyntheticPass-A19!", box),))
    approved = manager.output()
    after = before.copy()
    after[115:124, 120:180] = 226
    plan = manager.plan(after)
    assert plan.regions is not None
    assert not submit(manager, after, 2, (), plan=plan)
    assert manager.approved.frame_id == approved.frame_id
    assert manager.output().image is manager.approved.image
    assert manager.plan(after).reason == "recovery"


def test_full_scan_can_release_an_erased_value_at_a_flat_panel_corner():
    manager, before = setup()
    manager.regional = RegionalConfig(enabled=False)
    box = (60, 110, 160, 20)
    before[115:124, 68:200:2] = 45
    assert submit(manager, before, 1, (block("Parola: SyntheticPass-A19!", box),))
    after = np.full_like(before, 190)
    after[:121, :167] = 115
    assert submit(manager, after, 2, ())
    np.testing.assert_array_equal(manager.output().image, after)


@pytest.mark.parametrize("axis", [0, 1])
def test_full_scan_releases_erased_text_on_a_gradient(axis):
    manager, background = setup()
    box = (60, 110, 160, 20)
    if axis == 0:
        background[:] = (50 + np.arange(background.shape[0]) // 3)[:, None, None]
    else:
        background[:] = (50 + np.arange(background.shape[1]) // 4)[None, :, None]
    before = background.copy()
    before[115:124, 68:200:2] = 45
    hit = block("Parola: SyntheticPass-A19!", box)
    assert submit(manager, before, 1, (hit,))

    partial = before.copy()
    partial[115:124, 68:132] = background[115:124, 68:132]
    assert not submit(manager, partial, 2, ())
    assert not region_view(manager.output().image, box).any()
    assert submit(manager, background, 3, ())
    assert manager.output().metrics.mask_count == 0
    np.testing.assert_array_equal(manager.output().image, background)


@pytest.mark.parametrize("label", ["Şifre=", "Password:"])
def test_full_scan_releases_inline_mask_when_only_the_label_remains(label):
    manager, clean = setup()
    manager.regional = RegionalConfig(enabled=False)
    bounds = (60, 110, 160, 20)
    label_bounds = (60, 110, 48, 20)
    clean[115:124, 62:105:3] = 40
    before = clean.copy()
    before[115:124, 116:206:3] = 40
    assert submit(manager, before, 1, (block(f"{label} SyntheticPass-A19!", bounds),))
    assert submit(manager, before.copy(), 2, ())  # The engine briefly misses the unchanged text.

    partial = clean.copy()
    partial[115:124, 140:206:3] = 40
    partial[260:270, 300:335] = 40  # Unexplained change outside every mask prevents local publication.
    assert not submit(manager, partial, 3, (block(label, label_bounds),))
    assert not region_view(manager.output().image, bounds).any()
    held = manager.plan(partial.copy())
    assert held.reason == "coverage_retry_wait" and held.regions == ()
    assert not manager.queue(4, perf_counter(), plan=held)
    retry = manager.plan(partial.copy(), now=perf_counter() + 1)
    assert retry.reason == "coverage_context_retry" and retry.evidence and retry.regions is None
    unrelated = partial.copy()
    unrelated[200, 250] = 37  # An animation inside the OCR context, outside the old mask.
    assert manager.plan(unrelated, now=perf_counter() + 1).reason == "coverage_context_retry"
    assert not submit(manager, partial, 4, (block(label, bounds),), plan=retry)
    assert manager.plan(partial.copy()).reason == "coverage_retry_exhausted"
    assert manager.plan(partial.copy(), now=perf_counter() + .5).reason == "coverage_context_retry"

    assert submit(manager, clean, 5, (block(label, label_bounds),))
    assert manager.output().metrics.mask_count == 0
    np.testing.assert_array_equal(manager.output().image, clean)


def test_regional_scan_clears_inline_value_when_label_box_moves_slightly():
    manager, clean = setup()
    original_box = (60, 110, 160, 25)
    label = block("Password:", (58, 113, 52, 18))
    clean[117:126, 64:106:3] = 40
    before = clean.copy()
    before[117:126, 116:206:3] = 40
    assert submit(manager, before, 1, (block("Password: SyntheticPass-A19!", original_box),))
    plan = manager.plan(clean)
    assert plan.regions and any(contains(region, original_box) for region in plan.regions)
    assert submit(manager, clean, 2, (label,), plan=plan)
    assert manager.output().metrics.mask_count == 0


@pytest.mark.parametrize("manual_cover", [False, True])
def test_context_retry_can_publish_local_guard_and_then_release_erased_value(manual_cover):
    manager, clean = setup()
    box = (60, 110, 160, 25)
    original = clean.copy()
    original[117:126, 70:184:3] = 42
    assert submit(manager, original, 1, (block("Password: SyntheticPass-A19!", box),))
    partial = original.copy()
    partial[117:126, 70:120] = 226
    if manual_cover:
        manager.manual_masks = ((300, 260, 35, 10),)
        partial[260:270, 300:335] = 40
    assert not submit(manager, partial, 2, (), plan=Plan(None, "full"))
    retry = manager.plan(partial, now=perf_counter() + 1)
    assert submit(manager, partial, 3, (), plan=retry)
    assert manager.output().frame_id == 3 and manager.approved.coverage_anchors
    assert not region_view(manager.output().image, box).any()
    for mask in manager.manual_masks:
        assert not region_view(manager.output().image, mask).any()
    assert not manager.plan(partial).regions
    assert submit(manager, clean, 4, ())
    assert manager.output().frame_id == 4 and not manager.approved.coverage_anchors
    expected = clean.copy()
    for mask in manager.manual_masks:
        region_view(expected, mask)[:] = 0
    np.testing.assert_array_equal(manager.output().image, expected)


def test_context_retry_adds_label_evidence_to_previously_rejected_same_frame():
    manager, clean = setup()
    original = clean.copy()
    box = (60, 110, 160, 25)
    label = block("Password:", (60, 110, 48, 25))
    clean[117:126, 63:103:3] = 42
    original[:] = clean
    original[117:126, 122:185:3] = 42
    events = []
    manager.diagnostic = lambda name, **fields: events.append((name, fields))
    assert submit(manager, original, 1, (block("Password: SyntheticPass-A19!", box),))
    assert not submit(manager, clean, 2, (), plan=Plan(None, "full"))
    assert events[-1][1]["condition"] == "visible_old_foreground"
    retry = manager.plan(clean, now=perf_counter() + 1)
    assert submit(manager, clean, 3, (), plan=retry, evidence_texts=(label,))
    assert manager.output().frame_id == 3 and manager.output().metrics.mask_count == 0
    assert events[-1][1]["context_boxes"] == [label.bounds]
    assert "SyntheticPass" not in repr(events) and "Password:" not in repr(events)


def test_context_retry_bounds_work_for_alternating_cursor_variants():
    manager, image = setup()
    box = (60, 110, 160, 25)
    image[117:126, 70:184:3] = 42
    assert submit(manager, image, 1, (block("Password: SyntheticPass-A19!", box),))
    hidden = image.copy()
    hidden[117:126, 70:120] = 226
    hidden[20:32, 402:404] = 36
    visible = hidden.copy()
    visible[20:32, 399] = 35
    assert not submit(manager, hidden, 2, (), plan=Plan(None, "full"))
    assert not submit(manager, visible, 3, (), plan=Plan(None, "full"))
    for ident, variant in enumerate((hidden, visible), 4):
        retry = manager.plan(variant, now=perf_counter() + 1)
        assert retry.evidence and not submit(manager, variant, ident, (), plan=retry)
    assert manager.plan(hidden).reason == manager.plan(visible).reason == "coverage_retry_exhausted"
    assert manager.output().frame_id == 1


def test_coverage_distinguishes_an_unchanged_input_border_from_residual_text():
    manager, clean = setup()
    box = (60, 110, 160, 25)
    clean[111, 44:218] = 84
    clean[111:141, 217] = 84
    full = clean.copy()
    full[116:131, 70:184:4] = 42
    assert submit(manager, full, 1, (block("Password: SyntheticPass-A19!", box),))
    partial = full.copy()
    partial[116:131, 70:103] = 226
    assert not submit(manager, partial, 2, (), plan=Plan(None, "full"))
    assert submit(manager, clean, 3, (), plan=Plan(None, "full"))
    assert manager.output().metrics.mask_count == 0
    np.testing.assert_array_equal(manager.output().image, clean)


def test_value_location_masks_only_the_value_and_clears_on_in_place_edit():
    from dataclasses import replace

    manager, image = setup()
    prefix, value, suffix = "Password: ", "Value-9385!", " status"
    line = (20, 20, 200, 22)
    start, end = len(prefix), len(prefix + value)
    image[22:26, 20:96] = 37
    image[30:35, 96:169] = 58
    image[24:29, 186:220] = 72
    text = replace(block(prefix + value + suffix, line), words=(
        OcrWord(0, start - 1, (20, 20, 76, 22)), OcrWord(start, end, (96, 20, 73, 22)),
        OcrWord(end + 1, len(prefix + value + suffix), (186, 20, 34, 22)),
    ))
    assert submit(manager, image, 1, (text,))
    masked = manager.output().image
    np.testing.assert_array_equal(masked[22:26, :96], image[22:26, :96])
    np.testing.assert_array_equal(masked[24:29, 186:], image[24:29, 186:])
    assert not masked[30:35, 96:169].any()

    partial = image.copy()
    partial[30:35, 126:169] = 226
    retry = Plan(None, "context-test", evidence=(line,))
    assert submit(manager, partial, 2, (), plan=retry)
    assert not manager.output().image[30:35, 96:126].any()
    np.testing.assert_array_equal(manager.output().image[22:26, :96], partial[22:26, :96])

    empty = partial.copy()
    empty[30:35, 96:126] = 226
    assert submit(manager, empty, 3, (block(prefix.strip(), (20, 20, 76, 22)),
                                     block(suffix.strip(), (186, 20, 34, 22))))
    np.testing.assert_array_equal(manager.output().image, empty)


def test_unverified_value_location_holds_frame_instead_of_masking_the_line():
    from dataclasses import replace

    manager, image = setup()
    text = replace(block("Password: SyntheticPass-928!", (60, 110, 225, 24)), words=())
    assert not submit(manager, image, 1, (text,))
    assert manager.output().frame_id is None
    assert manager.output().failure == "Hassas değer konumu"
    retry = manager.plan(image, now=perf_counter() + 1)
    assert retry.evidence and retry.reason == "coverage_context_retry"


@pytest.mark.parametrize("outside_change", [False, True])
def test_partial_value_reuses_exact_previous_mask_only_if_changes_stay_covered(outside_change):
    from dataclasses import replace

    manager, original = setup(padding=0)
    line = (20, 20, 155, 22)
    prefix = "Password: "
    value = "Value-9385!"
    original[22:26, 20:96] = 37
    original[30:35, 96:169] = 58
    located = replace(block(prefix + value, line), words=(
        OcrWord(0, len(prefix)-1, (20, 20, 76, 22)),
        OcrWord(len(prefix), len(prefix + value), (96, 20, 73, 22)),
    ))
    assert submit(manager, original, 1, (located,))
    partial = original.copy()
    partial[30:35, 126:169] = 226
    if outside_change:
        partial[80:98, 101:160] = 52
    unlocated = replace(block(prefix + "Value-93", line), words=())
    assert submit(manager, partial, 2, (unlocated,), plan=Plan(None, "full")) is not outside_change
    output = manager.output()
    assert output.frame_id == (1 if outside_change else 2)
    np.testing.assert_array_equal(output.image[22:26, 20:96], original[22:26, 20:96])
    assert not output.image[30:35, 96:126].any()


def test_value_location_uses_verified_console_cells_when_glyphs_touch():
    from dataclasses import replace

    manager, image = setup()
    text = r"C:\Work\Demo> sifre=Synthetic-Color-A93!"
    box = (0, 42, 442, 27)
    words = ((0, 1, 4, 5), (1, 3, 16, 13), (3, 7, 36, 37), (7, 8, 80, 5), (8, 12, 92, 37),
             (12, 13, 136, 17), (14, 19, 156, 49), (19, 20, 212, 5), (20, 39, 224, 201), (39, 40, 432, 5))
    line = replace(block(text, box), words=tuple(OcrWord(a, b, (x, 42, w, 27)) for a, b, x, w in words))
    image[50:54, :143] = 40
    image[50:54, 154:439] = 40
    assert submit(manager, image, 1, (line,))
    masked = manager.output().image
    np.testing.assert_array_equal(masked[:, :220], image[:, :220])
    assert not masked[50:54, 220:439].any()


def test_full_scan_releases_replacement_only_when_old_ink_is_replaced():
    manager, before = setup()
    manager.regional = RegionalConfig(enabled=False)
    bounds = (60, 110, 160, 25)
    before[117:126, 70:160:3] = 40
    assert submit(manager, before, 1, (block("Password: SyntheticPass-A19!", bounds),))
    replacement = np.full_like(before, 226)
    replacement[117:126, 70:81] = 40  # some overlap with, but shapes distinct from, the old glyphs
    normal = block("Ordinary status", bounds)
    residual = replacement.copy()
    residual[117:126, 151:157:3] = 40
    assert not submit(manager, residual, 2, (normal,))
    assert not submit(manager, replacement, 3, (block("SyntheticPass", bounds),))
    assert submit(manager, replacement, 4, (normal,), plan=Plan(None, "forced-test"))
    assert manager.output().metrics.mask_count == 0


def test_recoloured_ink_is_held_until_a_full_scan_confirms_a_replacement():
    manager, before = setup()
    manager.regional = RegionalConfig(enabled=False)
    bounds = (60, 110, 160, 20)
    before[115:124, 68:200:2] = 45
    assert submit(manager, before, 1, (block("Parola: SyntheticPass-A19!", bounds),))
    prior = manager.output()
    after = np.full_like(before, 80)
    after[115:124, 68:144:2] = 250
    text = block("Ordinary context", (300, 125, 120, 12))
    assert not submit(manager, after, 2, (text,))
    assert manager.approved.frame_id == prior.frame_id
    assert manager.output().image is manager.approved.image

    after[115:124, 68:144:2] = 80
    after[115:124, 69:197:2] = 250
    assert submit(manager, after, 3, (text,))
    np.testing.assert_array_equal(manager.output().image, after)


def test_changed_public_label_for_same_sensitive_field_does_not_hold_the_approval():
    manager, before = setup()
    box = (60, 110, 180, 20)
    before[115:124, 68:230:2] = 45
    assert submit(manager, before, 1, (block("API token: Synthetic-Token-A1", box),))

    after = np.full_like(before, 190)
    after[115:124, 68:130:2] = 80
    after[115:124, 152:230:2] = 80
    label = block("API_KEY:", (60, 110, 76, 20))
    value = block("Synthetic-Key-B2", (150, 110, 90, 20))
    assert submit(manager, after, 2, (label, value))
    assert not np.any(region_view(manager.output().image, value.bounds))
    np.testing.assert_array_equal(manager.output().image[110:130, 60:136], after[110:130, 60:136])


def test_fresh_public_api_label_can_replace_the_old_email_position():
    manager, before = setup()
    bounds = (60, 110, 180, 20)
    before[115:124, 68:230:2] = 45
    assert submit(manager, before, 1, (block("export@example.invalid", bounds),))

    after = before.copy()
    after[110:130, 60:240] = 217
    after[115:124, 68:130:2] = 52
    after[115:124, 152:230:2] = 52
    label = block("API_KEY:", (60, 110, 76, 20))
    value = block("Synthetic-Key-B2", (150, 110, 90, 20))
    moved_email = block("export@example.invalid", (60, 230, 180, 20))
    after[235:244, 68:230:2] = 34
    assert submit(manager, after, 2, (label, value, moved_email))
    output = manager.output().image
    assert not np.any(region_view(output, value.bounds)) and not np.any(region_view(output, moved_email.bounds))
    np.testing.assert_array_equal(output[110:130, 60:136], after[110:130, 60:136])


@pytest.mark.parametrize("allow_unverified_guards", [False, True])
def test_full_scan_handles_uncertain_old_area_after_value_moves(allow_unverified_guards):
    manager, before = setup(allow_unverified_guards=allow_unverified_guards)
    manager.regional = RegionalConfig(enabled=False)
    old = block("export@example.invalid", (60, 110, 180, 20))
    before[115:124, 68:230:2] = 45
    assert submit(manager, before, 1, (old,))

    after = np.full_like(before, 190)
    after[115:124, 68:230:2] = 80  # The old area still has ambiguous strokes.
    moved = block(old.text, (350, 110, 180, 20))
    after[115:124, 358:520:2] = 45
    after[200, 600] = 32
    assert submit(manager, after, 2, (moved,)) is allow_unverified_guards
    output = manager.output()
    assert not np.any(region_view(output.image, old.bounds))
    if allow_unverified_guards:
        assert not np.any(region_view(output.image, moved.bounds))
        assert np.all(output.image[200, 600] == 32)
    else:
        assert output.frame_id == 1 and output.metrics.guarded_count == 0
        assert np.all(output.image[200, 600] == before[200, 600])

    cleared = after.copy()
    cleared[110:130, 60:240] = 190
    assert submit(manager, cleared, 3, (moved,))
    np.testing.assert_array_equal(region_view(manager.output().image, old.bounds), region_view(cleared, old.bounds))
    assert not np.any(region_view(manager.output().image, moved.bounds))


def test_full_scan_holds_last_approval_when_moved_value_is_not_recognized():
    manager, before = setup()
    manager.regional = RegionalConfig(enabled=False)
    old = block("export@example.invalid", (60, 110, 180, 20))
    before[115:124, 68:230:2] = 45
    assert submit(manager, before, 1, (old,))
    previous = manager.output()

    after = np.full_like(before, 190)
    after[115:124, 68:230:2] = 80
    after[115:124, 358:520:2] = 45
    unrelated = block("other@example.invalid", (350, 110, 180, 20))
    assert not submit(manager, after, 2, (unrelated,))
    assert manager.approved.frame_id == previous.frame_id
    assert manager.output().image is manager.approved.image


def test_prior_coverage_failure_keeps_the_last_masked_frame():
    manager, before = setup()
    manager.regional = RegionalConfig(motion=True)
    old = block("export@example.invalid", (60, 110, 180, 20))
    before[115:124, 68:230:2] = 45
    assert submit(manager, before, 1, (old,))

    rejected = np.full_like(before, 190)
    rejected[115:124, 68:230:2] = 80
    rejected[115:124, 358:520:2] = 45
    unrelated = block("other@example.invalid", (350, 110, 180, 20))
    assert not submit(manager, rejected, 2, (unrelated,), plan=Plan(None, "full_only"))
    assert manager.output().frame_id == 1
    assert manager.output().failure == "Hassas alan kapsamı"

    later = before.copy()
    later[210:220, 300:380] = (3, 41, 97)
    assert manager.interim_snapshot() is None
    assert manager.interim_output(later, perf_counter(), None) is None
    assert manager.output().image is manager.approved.image
    assert not region_view(manager.output().image, old.bounds).any()


@pytest.mark.parametrize("replace_pixel", [False, True])
def test_return_to_previous_clear_view_requires_exact_pixels_in_old_iban_area(replace_pixel):
    manager, clear = setup(padding=0)
    bounds = (60, 110, 180, 20)
    rng = np.random.default_rng(42)
    region_view(clear, bounds)[:] = rng.integers(20, 245, (20, 180, 3), dtype=np.uint8)
    assert submit(manager, clear, 1, ())

    tab = np.full_like(clear, 190)
    region_view(tab, bounds)[:] = rng.integers(20, 245, (20, 180, 3), dtype=np.uint8)
    iban = block("TR12 0000 00A1 2B34 56CD E789 01", bounds)
    assert submit(manager, tab, 2, (iban,), plan=Plan(None, "full"))
    assert not region_view(manager.output().image, bounds).any()

    returned = clear.copy()
    returned[300, 600] = 22  # An unrelated change on the returned tab.
    if replace_pixel:
        returned[110, 60] = 255
    assert submit(manager, returned, 3, (), plan=Plan(None, "full")) is not replace_pixel
    output = manager.output()
    assert output.frame_id == (2 if replace_pixel else 3)
    if not replace_pixel:
        np.testing.assert_array_equal(output.image, returned)


@pytest.mark.parametrize("outside_scan", [False, True])
def test_known_clear_view_reuses_only_pixels_outside_the_scanned_changes(outside_scan):
    manager, clear = setup(padding=0, context=14)
    assert submit(manager, clear, 1, ())
    iban = block("TR12 0000 00A1 2B34 56CD E789 01", (60, 110, 180, 20))
    tab = np.full_like(clear, 190)
    tab[115:124, 63:235:3] = 40
    assert submit(manager, tab, 2, (iban,), plan=Plan(None, "full"))
    returned = clear.copy()
    new = block("new@example.invalid", (450, 310, 110, 18))
    region_view(returned, new.bounds)[5:13, 5:100:3] = 40
    plan = manager.plan(returned)
    assert plan.reason == "clear_scene_return" and plan.base_id == 1
    if outside_scan:
        returned[120, 80] = 100
    assert submit(manager, returned, 3, (new,), plan=plan) is not outside_scan
    output = manager.output()
    assert output.frame_id == (2 if outside_scan else 3)
    if not outside_scan:
        assert output.metrics.mask_count == 1 and output.metrics.guarded_count == 0
        assert not region_view(output.image, new.bounds).any()
        np.testing.assert_array_equal(region_view(output.image, iban.bounds), region_view(clear, iban.bounds))


@pytest.mark.parametrize("has_ink", [False, True])
def test_iban_old_box_distinguishes_table_bands_from_remaining_digits(has_ink):
    manager, before = setup(padding=0)
    bounds = (60, 110, 180, 20)
    old = block("TR12 0000 00A1 2B34 56CD E789 01", bounds)
    before[115:124, 63:235:3] = 40
    assert submit(manager, before, 1, (old,))
    after = before.copy()
    after[112:116] = 197
    after[116:130] = 216
    after[130:133] = 201
    if has_ink:
        after[117:123, 63:235:3] = 40
    assert submit(manager, after, 2, (), plan=Plan(None, "full")) is not has_ink
    assert manager.output().frame_id == (1 if has_ink else 2)


@pytest.mark.parametrize("relocated_width", [0, 108, 180])
def test_picture_transition_requires_second_scan_and_rejects_unmasked_relocated_iban(relocated_width):
    manager, before = setup(padding=0)
    bounds = (60, 110, 180, 20)
    old = block("TR12 0000 00A1 2B34 56CD E789 01", bounds)
    before[115:124, 63:235:3] = 40
    assert submit(manager, before, 1, (old,))

    rng = np.random.default_rng(42)
    after = rng.integers(40, 210, before.shape, dtype=np.uint8)
    if relocated_width:
        region_view(after, (350, 220, relocated_width, 20))[:] = region_view(before, bounds)[:, :relocated_width]
    prepared = manager.plan(after)
    assert prepared.reason == "coverage_scene_check" and prepared.evidence
    assert not submit(manager, after, 2, (), plan=Plan(None, "full"))
    plan = manager.plan(after, now=perf_counter() + 1)
    assert plan.reason == "coverage_scene_retry"
    assert manager.queue(3, perf_counter(), plan=plan) and manager.begin(3)
    result = OcrResult(input_sizes=(manager.source.size,), regions=((0, 0, *manager.source.size),))
    assert manager.complete(Scan(3, after, False, result, None,
                                 evidence_regions=plan.evidence)) is (relocated_width == 0)
    if not relocated_width:
        assert manager.output().frame_id == 3
        assert manager.output().metrics.mask_count == 0
        np.testing.assert_array_equal(region_view(manager.output().image, bounds), region_view(after, bounds))
        np.testing.assert_array_equal(manager.output().image[250:], after[250:])
        updated = after.copy()
        updated[300, 600] = 24
        assert submit(manager, updated, 4, (), plan=Plan(None, "full"))
        assert manager.output().frame_id == 4
        assert np.all(manager.output().image[300, 600] == 24)
        assert manager.output().metrics.mask_count == 0


@pytest.mark.parametrize("proof", ["aligned", "stationary", "missing_evidence", "old_fragment"])
def test_iban_scene_recheck_uses_matched_pixels_to_finish_fresh_mask(proof):
    manager, before = setup(padding=0)
    old = block("TR12 0000 00A1 2B34 56CD E789 01", (60, 110, 180, 20))
    rng = np.random.default_rng(417)
    source = region_view(before, old.bounds)
    source[:] = rng.integers(25, 215, source.shape, dtype=np.uint8)
    assert submit(manager, before, 1, (old,))

    after = rng.integers(40, 210, before.shape, dtype=np.uint8)
    matched = (350, 220, 180, 20)
    region_view(after, matched)[:] = source
    if proof == "old_fragment":
        region_view(after, (60, 110, 180, 12))[:] = source[:12]
    current = block(old.text, (352, 221, 177, 18))
    plan = manager.plan(after)
    assert plan.reason == "coverage_scene_check" and plan.evidence
    assert manager.queue(2, perf_counter(), plan=plan) and manager.begin(2)
    result = OcrResult((current,), regions=((0, 0, *manager.source.size),), input_sizes=(manager.source.size,))
    evidence = () if proof in ("missing_evidence", "stationary") else plan.evidence
    assert manager.complete(Scan(2, after, False, result, None, evidence_regions=evidence))
    if proof == "stationary":
        assert manager.output().metrics.guarded_count == 1
        plan = manager.plan(after, now=perf_counter() + 2)
        assert plan.reason == "iban_guard_recheck" and plan.evidence
        assert manager.queue(3, perf_counter(), plan=plan) and manager.begin(3)
        assert manager.complete(Scan(3, after, False, result, None, evidence_regions=plan.evidence))
    output = manager.output()
    if proof in ("aligned", "stationary"):
        assert not output.metrics.guarded_count
        assert not region_view(output.image, matched).any()
        np.testing.assert_array_equal(region_view(output.image, old.bounds), region_view(after, old.bounds))
    else:
        assert output.metrics.guarded_count
        assert not region_view(output.image, old.bounds).any()


@pytest.mark.parametrize("context", ["column", "one_iban", "other_column", "invalid_full"])
def test_clipped_iban_is_masked_only_in_verified_account_column(context):
    manager, image = setup(padding=0)
    first = block("TR12 0000 00A1 2B34 56CD E789 01", (330, 52, 320, 22))
    second = block("TR95 9999 90X1 2345 6789 0123 45", (331, 97, 321, 22))
    value = "TR22 0012 0000 0000 1111 2222"
    if context == "invalid_full":
        value += " 00"
    partial = block(value, (40 if context == "other_column" else 330, 142, 295, 22))
    inputs = (first, partial) if context == "one_iban" else (first, second, partial)
    assert submit(manager, image, 1, inputs)
    output = manager.output()
    candidates = [mask for mask in output.masks if mask.status == Status.SUSPECTED]
    if context == "column":
        assert [mask.bounds for mask in candidates] == [(330, 142, 322, 22)]
        assert not region_view(output.image, candidates[0].bounds).any()
    else:
        assert not candidates
        np.testing.assert_array_equal(region_view(output.image, partial.bounds), region_view(image, partial.bounds))


def test_wrapped_uncertain_iban_suffix_and_cut_edge_stay_in_account_column():
    manager, frame = setup(padding=0)
    frame[:] = 31
    known = (block("TR12 0000 00A1 2B34 56CD E789 01", (331, 53, 315, 22)),
             block("TR95 9999 90X1 2345 6789 0123 45", (331, 103, 315, 22)))
    prefix = block("TR22 0012 0000 0000 1111 2222", (330, 169, 305, 23))
    suffix = block("Q1", (331, 192, 29, 22))
    unrelated = block("11", (45, 192, 29, 22))
    for item in (*known, prefix, suffix, unrelated):
        region_view(frame, item.bounds)[3:19, 3:-2:3] = 190
    frame[:8, 337:641:5] = 190
    assert submit(manager, frame, 1, (*known, prefix, suffix, unrelated))
    output = manager.output()
    assert not region_view(output.image, suffix.bounds).any()
    assert not output.image[:8, 337:641:5].any()
    np.testing.assert_array_equal(output.image[:, :300], frame[:, :300])
    assert len(output.masks) <= 6


@pytest.mark.parametrize("verified_column", [False, True])
def test_single_ocr_letter_repair_stays_inside_verified_iban_column(verified_column):
    manager, frame = setup(padding=0)
    full = next(value for check in range(2, 99)
                if valid_iban(value := f"TR{check:02d}0001000000000000000111"))
    corrupt = f"{full[:10]}O{full[11:]}"
    assert not valid_iban(corrupt)
    candidate = block(corrupt, (331, 172, 315, 22))
    known = (block("TR12 0000 00A1 2B34 56CD E789 01", (331, 53, 315, 22)),
             block("TR95 9999 90X1 2345 6789 0123 45", (331, 103, 315, 22)))
    inputs = known + (candidate,) if verified_column else (candidate,)
    assert submit(manager, frame, 1, inputs)
    region = region_view(manager.output().image, candidate.bounds)
    assert bool(region.any()) is not verified_column


def test_iban_coverage_failure_holds_previous_masked_table():
    manager, base = setup(padding=0)
    rng = np.random.default_rng(7)
    # Independent high-contrast anchors plus ordinary content to the left.
    rows = (block("TR12 0000 00A1 2B34 56CD E789 01", (360, 150, 270, 22)),
            block("TR95 9999 90X1 2345 6789 0123 45", (360, 220, 270, 22)))
    texture = rng.integers(32, 232, base.shape, dtype=np.uint8)
    base[:] = texture
    assert submit(manager, base, 1, rows)
    new = np.full_like(base, 221)
    new[:330] = base[80:]
    new[335:355, 370:590:2] = 40  # New unverified pixels beyond the old viewport.
    manager.fail("Hassas alan kapsamı")
    assert manager.interim_output(new, perf_counter(), None) is None
    assert manager.output().image is manager.approved.image
    for row in rows:
        assert not region_view(manager.output().image, row.bounds).any()


@pytest.mark.parametrize("observed", ["exact", "letter_misread", "different_digit"])
def test_stationary_account_table_handles_selection_and_occluded_suffix(observed):
    manager, baseline = setup(padding=0)
    rows = (
        block("TR12 0000 00A1 2B34 56CD E789 01", (331, 80, 305, 22)),
        block("TR95 9999 90X1 2345 6789 0123 45", (331, 135, 305, 22)),
    )
    full = next(value for check in range(2, 99)
                if valid_iban(value := f"TR{check:02d}0001000000000000000111"))
    grouped = " ".join(full[i:i+4] for i in range(0, len(full), 4))
    target = block(grouped, (331, 195, 305, 22))
    public = block("Bank label", (32, 195, 140, 22))
    for item in (*rows, target, public):
        region_view(baseline, item.bounds)[:] = 33
        region_view(baseline, item.bounds)[3:-3, 4:-4:3] = 180
    assert submit(manager, baseline, 1, (*rows, target, public))
    selected = baseline.copy()
    selected[74:222, 20:660] = np.maximum(selected[74:222, 20:660], 85)
    selected[192:220, 590:644] = 67
    matching_prefix = observed != "different_digit"
    partial_text = full[:22]
    if observed != "exact":
        partial_text = partial_text[:21] + ("O" if matching_prefix else str((int(partial_text[21]) + 1) % 10))
    partial = block(partial_text.strip(), (332, 194, 202, 24))
    assert submit(manager, selected, 2, (*rows, partial, public), plan=Plan(None, "full")) is matching_prefix
    if matching_prefix:
        old_ink = region_view(selected, target.bounds)[:, :, 0] == 180
        assert not region_view(manager.output().image, target.bounds)[old_ink].any()
        np.testing.assert_array_equal(region_view(manager.output().image, public.bounds),
                                      region_view(selected, public.bounds))
        assert submit(manager, selected, 3, (*rows, partial, public), plan=Plan(None, "full"))
        assert len(manager.approved.coverage_anchors) <= 1
    else:
        assert manager.output().image is manager.approved.image


def test_guarded_mask_allows_unrelated_regional_update_and_rechecks_its_own_area():
    manager, before = setup()
    old = block("export@example.invalid", (60, 110, 180, 20))
    before[115:124, 68:230:2] = 45
    assert submit(manager, before, 1, (old,))
    after = np.full_like(before, 190)
    after[115:124, 68:230:2] = 80
    moved = block(old.text, (350, 110, 180, 20))
    after[115:124, 358:520:2] = 45
    assert submit(manager, after, 2, (moved,), plan=Plan(None, "full"))
    assert manager.approved.coverage_anchors

    changed = after.copy()
    changed[310:326, 620:696:3] = 40
    new = block("new@example.invalid", (615, 306, 90, 24))
    regional = manager.plan(changed)
    assert regional.reason == "regional"
    assert submit(manager, changed, 3, (new,), plan=regional)
    for hit in (old, moved, new):
        assert not np.any(region_view(manager.output().image, hit.bounds))
    assert manager.output().frame_id == 3
    assert manager.approved.coverage_anchors

    erased = changed.copy()
    erased[110:130, 60:240] = 190
    assert manager.plan(erased).reason == "guarded_area_recheck"
    assert submit(manager, erased, 4, (moved, new))
    assert not manager.approved.coverage_anchors
    np.testing.assert_array_equal(region_view(manager.output().image, old.bounds), region_view(erased, old.bounds))


def test_recognized_replacement_ignores_old_value_inside_a_current_mask():
    old = np.full((20, 100, 3), 226, np.uint8)
    old[5:15, 5:50:3] = 40
    current = np.full_like(old, 226)
    current[6:14, 6:40:3] = 40
    visible = np.ones((20, 100), dtype=bool)
    visible[:, 50:] = False  # The moved value is already masked here.
    finding, = analyze_sensitive(1, OcrResult((block("export@example.invalid", (0, 0, 100, 20)),)), (100, 20)).findings
    ordinary = block("ordinary context", (0, 0, 50, 20))
    moved = block("export@example.invalid", (50, 0, 50, 20))
    scan = Scan(2, current, False, OcrResult((ordinary, moved)), None)
    assert _recognized_replacement(finding, scan, (0, 0, 100, 20), visible, old, current)
    assert not _recognized_replacement(finding, scan, (0, 0, 100, 20), np.ones_like(visible), old, current)
    recoloured = np.full_like(current, 190)
    recoloured[0, :50] = 191  # Different background defeats the simple edge palette model.
    recoloured[6:14, 6:40:3] = 40
    assert _recognized_replacement(finding, scan, (0, 0, 100, 20), visible, old, recoloured,
                                   np.array([190, 190, 190], dtype=np.uint8))


def test_moved_value_does_not_accumulate_old_mask_when_replacement_is_recognized():
    manager, before = setup(padding=0)
    manager.regional = RegionalConfig(enabled=False)
    old = block("export@example.invalid", (60, 110, 180, 20))
    before[115:124, 68:230:3] = 40
    assert submit(manager, before, 1, (old,))

    after = np.full_like(before, 190)
    after[116:124, 69:120:3] = 40
    after[115:124, 140:300:3] = 40
    normal = block("ordinary context", (60, 110, 70, 20))
    moved = block(old.text, (130, 110, 180, 20))
    assert submit(manager, after, 2, (normal, moved))
    assert manager.output().metrics.mask_count == 1
    np.testing.assert_array_equal(region_view(manager.output().image, (60, 110, 70, 20)),
                                  region_view(after, (60, 110, 70, 20)))


def test_fast_transient_and_boundary_fallback_do_not_replace_current_approval():
    manager, starting = setup()
    assert submit(manager, starting, 1, ())
    before = manager.output()
    transient = starting.copy()
    transient[141:144, 203:207] = 40
    plan = manager.plan(transient)
    ident = 2
    assert manager.queue(ident, perf_counter(), plan=plan) and manager.begin(ident)
    assert not manager.queue(ident + 1, perf_counter(), plan=manager.plan(starting))
    assert manager.output().image is before.image
    bounds, = plan.regions
    x, y, w, h = bounds
    assert contains(bounds, (203, 141, 4, 3))
    edge = block("Parola: SyntheticPass-A19!", (x+1, y+15, w-10, 15))
    result = OcrResult((edge,), regions=plan.regions, input_sizes=((w, h),))
    assert not manager.complete(Scan(ident, transient, True, result, None))
    assert manager.output().image is before.image
    assert manager.plan(starting).reason == "recovery"
    assert submit(manager, starting, ident + 1, ())
    np.testing.assert_array_equal(manager.output().image, starting)


def test_many_masks_cover_overlapping_values_but_distant_label_has_no_match():
    manager, image = setup()
    items = tuple(block(f"Parola: Synthetic-{i:02}!", (24 + 173 * (i % 4), 50 + 31 * (i // 4), 151, 18))
                  for i in range(32))
    label = block("API_KEY:", (24, 343, 73, 18))
    far = block("Synthetic-Distant-Key", (340, 343, 175, 18))
    assert submit(manager, image, 1, (*items, label, far))
    output = manager.output().image
    assert all(not np.any(region_view(output, item.bounds)) for item in items)
    assert np.all(region_view(output, far.bounds) == 226)


def test_disjoint_changed_crops_keep_iban_context_and_clear_old_mask_coordinates():
    manager, before = setup(context=8)
    old = block("Parola: SyntheticPass-A19!", (450, 60, 180, 18))
    first = block("IBAN: TR12 0000 00A1", (22, 185, 208, 17))
    second = block("2B34 56CD E789 01", (44, 208, 155, 17))
    before[64:67, 470:476] = 77
    assert submit(manager, before, 1, (first, second, old))

    moved = block(old.text, (455, 270, 180, 18))
    after = before.copy()
    after[64:67, 470:476] = 226
    after[215:218, 110:113] = 77
    after[270:288, 455:635] = 77
    plan = manager.plan(after)
    assert plan.regions is not None and len(plan.regions) >= 3
    current = (first, second, moved)
    scanned = tuple(item for item in current if any(contains(region, item.bounds) for region in plan.regions))
    assert submit(manager, after, 2, scanned, plan=plan)
    output = manager.output().image
    assert all(not np.any(region_view(output, item.bounds)) for item in current)
    np.testing.assert_array_equal(region_view(output, old.bounds), region_view(after, old.bounds))


def test_regional_ocr_disagreement_on_unchanged_iban_requires_full_recovery():
    manager, before = setup()
    iban = block("IBAN: TR12 0000 00A1 2B34 56CD E789 01", (28, 140, 300, 21))
    assert submit(manager, before, 1, (iban,))
    approved = manager.output()
    after = before.copy()
    after[111:115, 115:235] = 78
    plan = manager.plan(after)
    assert plan.regions is not None and any(contains(region, iban.bounds) for region in plan.regions)
    corrupted = block("IBAN: TR12 0000 00A1 2B34 56CD E789 O1", iban.bounds)
    assert not submit(manager, after, 2, (corrupted,), plan=plan)
    assert manager.output().image is approved.image
    assert manager.plan(after).reason == "recovery"
    assert submit(manager, after, 3, (iban,))
    assert not np.any(region_view(manager.output().image, iban.bounds))


def test_regional_ocr_punctuation_change_in_normal_text_keeps_approval():
    manager, before = setup()
    title = block("Sample | Pending", (30, 140, 150, 21))
    assert submit(manager, before, 1, (title,))
    after = before.copy()
    after[110:115, 70:170] = 68
    plan = manager.plan(after)
    replacement = block("Sample Pending", title.bounds)
    assert plan.regions is not None
    assert submit(manager, after, 2, (replacement,), plan=plan)
    assert manager.output().metrics.mode == "regional"


def test_regional_ocr_disagreement_in_a_separate_credential_label_keeps_the_mask():
    manager, before = setup()
    label = block("API_KEY:", (50, 103, 72, 18))
    key = block("Synthetic-Local-Key-A1", (146, 103, 200, 18))
    assert submit(manager, before, 1, (label, key))
    approved = manager.output()
    assert not np.any(region_view(approved.image, key.bounds))
    after = before.copy()
    after[76:80, 60:202] = 75
    plan = manager.plan(after)
    assert plan.regions is not None and any(contains(region, key.bounds) for region in plan.regions)
    misread = block("API_KFY:", label.bounds)
    assert not submit(manager, after, 2, (misread, key), plan=plan)
    assert manager.output().image is approved.image


def test_api_field_recovers_the_measured_stage7_gap_and_masks_only_the_value():
    manager, frame = setup()
    label = block("API_KEY:", (21, 82, 83, 28))
    value = block("Synthetic-Edited-Eval7-Key-B2", (214, 84, 238, 25))
    blocks = (value, label)  # OCR return order must not determine reading order.
    hit, = analyze_sensitive(1, OcrResult(blocks), (760, 410)).findings
    assert hit.category == Category.API_KEY and hit.status == Status.SUSPECTED
    assert hit.source_bounds == value.bounds and hit.label_sources[0].block is label
    assert submit(manager, frame, 1, blocks)
    output = manager.output().image
    assert not np.any(region_view(output, value.bounds))
    assert np.all(region_view(output, label.bounds) == 226)


@pytest.mark.parametrize(("label", "value", "extra"), [
    ("API key", "SyntheticFolder2026", None),
    ("Authorization:", "SyntheticFolder2026", None),
    ("API key:", "ReleaseNotes", None),
    ("API key:", "12345678", None),
    ("API key:", "build 2026 local", None),
    ("API key:", "SyntheticFolder2026", ("Version:", (143, 85, 48, 24))),
])
def test_wide_gap_api_rule_does_not_match_unrelated_fields(label, value, extra):
    blocks = [block(label, (21, 82, 83, 28)), block(value, (214, 84, 238, 25))]
    if extra:
        blocks.append(block(*extra))
    findings = analyze_sensitive(1, OcrResult(tuple(blocks)), (760, 410)).findings
    assert not any(hit.category == Category.API_KEY for hit in findings)


@pytest.mark.parametrize(("last", "verified"), [("6789 0123 45", True), ("6789 0123 46", False)])
def test_independent_three_line_iban_requires_a_valid_checksum(last, verified):
    manager, frame = setup()
    parts = (block("IBAN: TR95 9999", (30, 40, 147, 24)), block("90X1 2345", (76, 68, 112, 24)),
             block(last, (78, 96, 120, 23)))
    hits = analyze_sensitive(1, OcrResult(parts), (760, 410)).findings
    iban = [hit for hit in hits if hit.category == Category.IBAN and hit.status == Status.VERIFIED]
    if verified:
        assert len(iban) == 1 and iban[0].value == "TR95999990X123456789012345"
        assert {source.block for source in iban[0].sources} == set(parts)
    else:
        assert not iban
    assert submit(manager, frame, 1, parts)
    output = manager.output().image
    assert all((not np.any(region_view(output, item.bounds))) == verified for item in parts)


def test_clear_cache_covers_small_scene_change_after_email_was_masked():
    manager, clear = setup(padding=0)
    assert submit(manager, clear, 1, ())
    secret = block("export@example.invalid", (60, 110, 180, 20))
    changed = clear.copy()
    region_view(changed, secret.bounds)[4:15, 6:160:3] = 47
    assert submit(manager, changed, 2, (secret,), plan=Plan(None, "full"))
    manager._force_full = True
    remaining = changed.copy()
    remaining[300, 600] = 42
    assert manager.plan(remaining).reason == "recovery"
    returned = clear.copy()
    returned[300, 600] = 42
    plan = manager.plan(returned)
    assert plan.reason == "clear_scene_return"
    assert submit(manager, returned, 3, (), plan=plan)
    assert manager.output().metrics.mask_count == 0
    np.testing.assert_array_equal(manager.output().image, returned)


@pytest.mark.parametrize("evidence_finished", [False, True])
def test_clear_baseline_allows_local_guard_only_after_context_ocr(evidence_finished):
    manager, clear = setup(padding=0)
    assert submit(manager, clear, 1, ())
    box = (60, 110, 180, 20)
    before = clear.copy()
    before[115:124, 66:230:3] = 44
    before[300:307, 600:650] = 33
    assert submit(manager, before, 2, (block("export@example.invalid", box),), plan=Plan(None, "full"))
    current = clear.copy()
    current[115:124, 66:140:3] = 44
    plan = Plan(None, "coverage_context_retry", evidence=(box,))
    assert manager.queue(3, perf_counter(), plan=plan) and manager.begin(3)
    result = OcrResult(input_sizes=(manager.source.size,))
    assert manager.complete(Scan(3, current, False, result, None,
                                 evidence_regions=plan.evidence if evidence_finished else ())) is evidence_finished
    if evidence_finished:
        assert manager.output().metrics.guarded_count == 1
        assert not np.any(region_view(manager.output().image, box))
        np.testing.assert_array_equal(manager.output().image[300:], clear[300:])


@pytest.mark.parametrize("ocr_missed", [False, True])
def test_exact_return_to_previously_approved_protected_view_clears_stale_guards(ocr_missed):
    manager, original = setup(padding=0)
    old = block("export@example.invalid", (60, 110, 180, 20))
    original[115:124, 68:230:2] = 45
    assert submit(manager, original, 1, (old,))
    scrolled = np.full_like(original, 190)
    scrolled[115:124, 68:230:2] = 80
    moved = block(old.text, (350, 110, 180, 20))
    scrolled[115:124, 358:520:2] = 45
    assert submit(manager, scrolled, 2, (moved,), plan=Plan(None, "full"))
    assert manager.approved.coverage_anchors
    assert submit(manager, original.copy(), 3, () if ocr_missed else (old,), plan=Plan(None, "full"))
    assert manager.output().metrics.guarded_count == 0
    assert manager.output().metrics.mask_count == 1
    assert not np.any(region_view(manager.output().image, old.bounds))


def test_context_scan_merges_one_value_extent_but_keeps_a_separate_occurrence():
    manager, image = setup(padding=0)
    original = block("TR12 0000 00A1 2B34 56CD E789 01", (30, 60, 257, 24))
    wider = block(original.text, (29, 60, 259, 24))
    duplicate_value_elsewhere = block(original.text, (400, 145, 255, 24))
    plan = Plan(None, "context-test", evidence=((0, 0, *manager.source.size),))
    assert submit(manager, image, 1, (original,), plan=plan, evidence_texts=(wider, duplicate_value_elsewhere))
    assert len(manager.approved.protected) == 2
    assert not region_view(manager.output().image, wider.bounds).any()
    assert not region_view(manager.output().image, duplicate_value_elsewhere.bounds).any()


@pytest.mark.parametrize("proof", ["verified_desktop", "no_baseline", "altered_lower_band"])
def test_window_shrink_carves_only_proven_wallpaper_band_from_partial_iban_guard(proof):
    manager, _ = setup(padding=0)
    desktop = np.random.default_rng(5).integers(30, 220, (410, 760, 3), dtype=np.uint8)
    ident = 1
    if proof != "no_baseline":
        assert submit(manager, desktop, ident, ())
        ident += 1

    window = desktop.copy()
    window[25:175, 35:560] = 205
    old_box = (230, 140, 230, 16)
    region_view(window, old_box)[4:12, 8:215:5] = 28
    iban = "TR12 0000 00A1 2B34 56CD E789 01"
    assert submit(manager, window, ident, (block(iban, old_box),), plan=Plan(None, "full"))
    ident += 1

    shrunk = desktop.copy()
    shrunk[25:149, 35:560] = window[25:149, 35:560]
    if proof == "altered_lower_band":
        shrunk[149:156, 238:445:5] = 95
    moved_box = (230, 67, 230, 16)
    region_view(shrunk, moved_box)[:] = region_view(window, old_box)

    regional = manager.plan(shrunk)
    assert regional.regions is not None
    assert not submit(manager, shrunk, ident, (block(iban, moved_box),), plan=regional)
    ident += 1
    recovery = manager.plan(shrunk)
    assert recovery.reason == "recovery" and recovery.regions is None
    assert submit(manager, shrunk, ident, (block(iban, moved_box),), plan=recovery)

    output = manager.output()
    assert not region_view(output.image, moved_box).any()
    assert not region_view(output.image, (230, 140, 230, 9)).any()
    origins = {(detail.bounds, detail.category, detail.origin) for detail in output.masks}
    if proof == "verified_desktop":
        assert origins == {
            (moved_box, Category.IBAN, "ocr_or_cache"),
            ((230, 140, 230, 9), Category.IBAN, "guarded"),
        }
        np.testing.assert_array_equal(region_view(output.image, (230, 149, 230, 7)),
                                      region_view(desktop, (230, 149, 230, 7)))
        changed = shrunk.copy()
        changed[155, 238:445:5] = 28
        assert submit(manager, changed, ident + 1, (block(iban, moved_box),), plan=Plan(None, "full"))
        assert not region_view(manager.output().image, old_box).any()
        cleared = shrunk.copy()
        cleared[140:149, 230:460] = 205
        assert submit(manager, cleared, ident + 2, (block(iban, moved_box),))
        assert manager.output().metrics.guarded_count == 0
        np.testing.assert_array_equal(region_view(manager.output().image, old_box),
                                      region_view(cleared, old_box))
    else:
        assert origins == {
            (moved_box, Category.IBAN, "ocr_or_cache"),
            (old_box, Category.IBAN, "guarded"),
        }
        assert not region_view(output.image, old_box).any()


@pytest.mark.parametrize("proof", ["verified_desktop", "missing_context", "unverified_pixel"])
def test_context_retry_approves_partial_iban_at_shrunk_window_edge_without_duplicate_iban(proof):
    manager, _ = setup(padding=0)
    desktop = np.random.default_rng(7).integers(30, 220, (410, 760, 3), dtype=np.uint8)
    assert submit(manager, desktop, 1, ())

    window = desktop.copy()
    window[25:175, 35:560] = 205
    top_iban = block("TR12 0000 00A1 2B34 56CD E789 01", (230, 67, 230, 16))
    bottom_iban = block("TR95 9999 90X1 2345 6789 0123 45", (230, 140, 230, 16))
    for item in (top_iban, bottom_iban):
        region_view(window, item.bounds)[4:12, 8:215:5] = 28
    assert submit(manager, window, 2, (top_iban, bottom_iban), plan=Plan(None, "full"))

    shrunk = desktop.copy()
    shrunk[25:149, 35:560] = window[25:149, 35:560]
    if proof == "unverified_pixel":
        shrunk[165, 70] ^= 255
    assert not submit(manager, shrunk, 3, (top_iban,), plan=Plan(None, "full"))
    retry = manager.plan(shrunk, now=perf_counter() + 1)
    assert retry.reason == "coverage_context_retry" and retry.evidence
    assert manager.queue(4, perf_counter(), plan=retry) and manager.begin(4)
    result = OcrResult((top_iban,), regions=((0, 0, *manager.source.size),), input_sizes=(manager.source.size,))
    evidence = () if proof == "missing_context" else retry.evidence
    accepted = manager.complete(Scan(4, shrunk, False, result, None, evidence_regions=evidence))
    assert accepted == (proof == "verified_desktop")

    output = manager.output()
    if not accepted:
        assert output.frame_id == 2
        assert not region_view(output.image, bottom_iban.bounds).any()
        return
    assert {(detail.bounds, detail.origin) for detail in output.masks} == {
        (top_iban.bounds, "ocr_or_cache"),
        ((230, 140, 230, 9), "guarded"),
    }
    assert not region_view(output.image, (230, 140, 230, 9)).any()
    np.testing.assert_array_equal(region_view(output.image, (230, 149, 230, 7)),
                                  region_view(desktop, (230, 149, 230, 7)))


@pytest.mark.parametrize("residual_ink", [False, True])
def test_shifted_interior_iban_keeps_guard_when_margin_is_unverified(residual_ink):
    manager, frame = setup(padding=12)
    frame[25:300, 35:560] = 245
    iban = "TR12 0000 00A1 2B34 56CD E789 01"
    old_box = (230, 70, 230, 16)
    region_view(frame, old_box)[4:12, 2:229:3] = 28
    assert submit(manager, frame, 1, (block(iban, old_box),))

    shifted = np.full_like(frame, 226)
    shifted[25:300, 35:560] = 245
    shifted[84, 50:540] = 210
    new_box = (246, 66, 230, 16)
    region_view(shifted, new_box)[4:12, 2:229:3] = 28
    if residual_ink:
        shifted[75:81, 228:234] = 28
    assert submit(manager, shifted, 2, (block(iban, new_box),), plan=Plan(None, "full"))
    assert [detail.origin for detail in manager.output().masks] == ["ocr_or_cache", "guarded"]
    assert not region_view(manager.output().image, old_box).any()


@pytest.mark.parametrize("changed_incoming", [False, True])
def test_scrolling_iban_table_uses_exact_motion_when_larger_text_is_static(changed_incoming):
    manager, base = setup(padding=0)
    rng = np.random.default_rng(541)
    headers = tuple(block("Sabit arayüz metni", (x, y, 260, 16))
                    for x in (20, 395) for y in (10, 35, 60, 85))
    for header in headers:
        pixels = region_view(base, header.bounds)
        pixels[:] = rng.integers(30, 220, pixels.shape, dtype=np.uint8)
    table = rng.integers(30, 220, (268, 360, 3), dtype=np.uint8)
    rows = (block("TR12 0000 00A1 2B34 56CD E789 01", (195, 165, 190, 16)),
            block("TR95 9999 90X1 2345 6789 0123 45", (195, 235, 190, 16)))
    previous_rows = ()
    for ident, offset in enumerate((0, 24, 48, 24, 0), 1):
        image = base.copy()
        image[120:340, 140:500] = table[48-offset:268-offset]
        visible = tuple(block(row.text, (row.bounds[0], row.bounds[1] + offset, *row.bounds[2:])) for row in rows)
        if changed_incoming and ident == 2:
            image[165, 195] ^= 255
        assert submit(manager, image, ident, (*headers, *visible), plan=Plan(None, "full"))
        output = manager.output()
        assert all(not region_view(output.image, row.bounds).any() for row in visible)
        if changed_incoming and ident == 2:
            assert any(mask.origin == "guarded" and mask.bounds == rows[0].bounds for mask in output.masks)
            return
        assert {mask.bounds for mask in output.masks} == {row.bounds for row in visible}
        for old in previous_rows:
            np.testing.assert_array_equal(region_view(output.image, old.bounds), region_view(image, old.bounds))
        previous_rows = visible

@pytest.mark.parametrize("duplicate", [False, True])
def test_scroll_margin_requires_local_coverage_and_rejects_distant_copy(duplicate):
    manager, before = setup(padding=0)
    box = (60, 110, 180, 20)
    old = block("TR12 0000 00A1 2B34 56CD E789 01", box)
    region_view(before, box)[:] = np.random.default_rng(44).integers(30, 210, (20, 180, 3), dtype=np.uint8)
    assert submit(manager, before, 1, (old,))
    after = before.copy()
    if duplicate:
        region_view(after, (350, 220, 180, 20))[:] = region_view(before, box)
    margins = []
    values = ((manager.approved.protected[0], before),)
    assert manager._old_iban_pixels_covered(after, ((60, 111, 180, 19),), values,
                                            scroll_margins=margins) is (not duplicate)
    if not duplicate:
        assert box in [entry[2] for entry in margins]
