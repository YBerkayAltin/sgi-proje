from dataclasses import replace

import numpy as np
import pytest

from mask_eval import (
    UNLABELED_AREA_LABEL,
    evaluate_gold_transition,
    evaluate_safe_output,
    extract_stage_latency,
    summarize_evaluations,
)
from regional import translate
from robustness import Gold
from safe_frame import FrameState, MaskDetail, SafeFrameManager, SafeMetrics, SafeOutput
from sensitive_rules import Category, Status
from test_motion import sample, shifted
from test_regional import CONFIG, SIZE, SOURCE, submit


def _output(
    size,
    masks=(),
    *,
    frame_id=1,
    state=FrameState.PROCESSED,
    failure=None,
    metrics=None,
    black_image=True,
):
    width, height = size
    fill = 0 if black_image else 255
    image = np.full((height, width, 3), fill, dtype=np.uint8)
    return SafeOutput(image, state, frame_id=frame_id, metrics=metrics, failure=failure, masks=tuple(masks))


def test_exact_2d_union_strict_coverage_and_any_category_can_cover():
    size = (200, 120)
    golds = (
        Gold(Category.EMAIL, "partial@example.invalid", Status.CANDIDATE, ((10, 10, 20, 10),)),
        Gold(Category.EMAIL, "mixed@example.invalid", Status.CANDIDATE, ((60, 10, 20, 10),)),
        Gold(Category.EMAIL, "missed@example.invalid", Status.CANDIDATE, ((120, 10, 20, 10),)),
        Gold(Category.IBAN, "TR12000000A12B3456CDE78901", Status.VERIFIED, ((10, 50, 20, 10), (25, 50, 20, 10))),
    )
    masks = (
        # L-shaped union leaves only pixel (29, 19) uncovered; bounding-box cover would misclassify as full.
        MaskDetail((10, 10, 19, 10), Category.EMAIL, "ocr_or_cache", Status.CANDIDATE),
        MaskDetail((10, 10, 20, 9), "visual:private_email", "visual_model", Status.CANDIDATE),
        # Non-email published categories (visual person + manual) cover the second gold email completely.
        MaskDetail((60, 10, 12, 10), "visual:private_person", "visual_model", Status.CANDIDATE),
        MaskDetail((70, 10, 10, 10), None, "manual", None),
        # Multi-box overlapping gold IBAN has exact union area 35 * 10 = 350 px (not 400 px).
        MaskDetail((10, 50, 35, 10), Category.IBAN, "ocr_or_cache", Status.VERIFIED),
    )
    # The black output alone says nothing about the applied mask geometry.
    ordinary = np.zeros((size[1], size[0]), dtype=bool)
    ordinary[10:20, 80:90] = True
    ordinary[10:14, 75:85] = True
    extra_visual = MaskDetail((75, 10, 10, 4), "visual:private_person", "visual_model", Status.CANDIDATE)
    measured = evaluate_safe_output(_output(size, (*masks, extra_visual)), size, golds, frame_id=1,
                                    ordinary_pixels=ordinary)

    assert measured["published"] is True
    partial, mixed, missed, iban = measured["gold"]
    assert partial["coverage_status"] == "partial"
    assert partial["covered_pixels"] == 199 and partial["total_pixels"] == 200
    assert partial["covered"] == pytest.approx(199 / 200)
    assert partial["ocr_visual_pair"] is True

    assert mixed["coverage_status"] == "full" and mixed["covered"] == 1.0
    assert mixed["mask_categories"] == ["manual", "visual:private_person"]
    assert mixed["ocr_visual_pair"] is False

    assert missed["coverage_status"] == "missed" and missed["covered"] == 0.0 and missed["covered_pixels"] == 0
    assert iban["coverage_status"] == "full" and iban["total_pixels"] == 350 and iban["covered_pixels"] == 350

    assert measured["email_coverage"]["total"] == 3
    assert measured["email_coverage"]["full"] == 1
    assert measured["email_coverage"]["partial"] == 1
    assert measured["email_coverage"]["missed"] == 1
    assert measured["email_coverage"]["ocr_visual_pair"] == 1
    assert measured["email_only_coverage"]["missed"] == 2
    assert measured["ordinary_pixels_masked"] == 20
    assert measured["ordinary_pixels_by_category"]["visual:private_person"] == 20


@pytest.mark.parametrize(
    ("approved", "state", "published_id"),
    [
        (False, FrameState.FAILED, 1),
        (False, FrameState.PROCESSED, 2),
        (True, FrameState.STALE, 2),
        (True, FrameState.PROCESSED, 1),
    ],
)
def test_unpublished_or_stale_frame_is_not_scored_and_tracks_email_gold(approved, state, published_id):
    size = (160, 80)
    golds = (
        Gold(Category.EMAIL, "hold@example.invalid", Status.CANDIDATE, ((10, 10, 40, 12),)),
        Gold(Category.IBAN, "TR12000000A12B3456CDE78901", Status.VERIFIED, ((10, 36, 60, 12),)),
    )
    stale_masks = (MaskDetail((10, 10, 40, 12), Category.EMAIL, "ocr_or_cache", Status.CANDIDATE),)
    output = _output(size, stale_masks, frame_id=published_id, state=state, failure="Hassas alan kapsamı")

    measured = evaluate_safe_output(output, size, golds, frame_id=2, approved=approved)
    assert measured["published"] is False
    assert measured["gold"] == []
    assert measured["email_coverage"] is None
    assert measured["unpublished_gold_count"] == 2
    assert measured["unpublished_email_gold_count"] == 1

    summary = summarize_evaluations([measured])
    assert summary["frames"] == 1
    assert summary["published_frames"] == 0
    assert summary["unpublished_frames"] == 1
    assert summary["unpublished_gold"] == 2
    assert summary["unpublished_email_gold"] == 1
    assert summary["email_coverage"]["total"] == 0


def test_multipart_ocr_is_not_ocr_visual_pair_and_separate_golds_do_not_pair():
    size = (240, 120)
    golds = (
        Gold(Category.EMAIL, "split@example.invalid", Status.CANDIDATE, ((10, 10, 40, 12),)),
        Gold(Category.EMAIL, "visual@example.invalid", Status.CANDIDATE, ((10, 40, 40, 12),)),
        Gold(Category.EMAIL, "paired@example.invalid", Status.CANDIDATE, ((10, 70, 40, 12),)),
    )
    masks = (
        MaskDetail((10, 10, 20, 12), Category.EMAIL, "ocr_or_cache", Status.CANDIDATE),
        MaskDetail((30, 10, 20, 12), Category.EMAIL, "ocr_or_cache", Status.CANDIDATE),
        MaskDetail((10, 40, 40, 12), "visual:private_email", "visual_model", Status.CANDIDATE),
        MaskDetail((10, 70, 25, 12), Category.EMAIL, "ocr_or_cache", Status.CANDIDATE),
        MaskDetail((30, 70, 20, 12), "visual:private_email", "visual_model", Status.CANDIDATE),
    )
    measured = evaluate_safe_output(_output(size, masks, frame_id=1), size, golds, frame_id=1)

    split, visual_only, paired = measured["gold"]
    assert split["touching_mask_count"] == 2 and split["mask_origins"] == ["ocr_or_cache"]
    assert split["ocr_visual_pair"] is False
    assert visual_only["touching_mask_count"] == 1 and visual_only["mask_origins"] == ["visual_model"]
    assert visual_only["ocr_visual_pair"] is False
    assert paired["touching_mask_count"] == 2 and paired["mask_origins"] == ["ocr_or_cache", "visual_model"]
    assert paired["ocr_visual_pair"] is True
    assert measured["email_coverage"]["ocr_visual_pair"] == 1
    assert measured["email_coverage"]["by_origin_combo"] == {
        "ocr_or_cache": 1,
        "ocr_or_cache+visual_model": 1,
        "visual_model": 1,
    }


def test_email_outside_gold_respects_all_sensitive_labels_real_naming_and_clean_split():
    size = (200, 100)
    golds_with_email = (
        Gold(Category.EMAIL, "one@example.invalid", Status.CANDIDATE, ((10, 10, 40, 10),)),
        Gold(Category.API_KEY, "sk-proj-synthetic-token", Status.CANDIDATE, ((10, 40, 40, 10),)),
    )
    masks_email_frame = (
        # Covers gold email + overhangs by 10x10 = 100 px.
        MaskDetail((10, 10, 50, 10), Category.EMAIL, "ocr_or_cache", Status.CANDIDATE),
        # Email-typed mask overlapping a non-email sensitive gold (API_KEY): must not count as unlabeled.
        MaskDetail((10, 40, 40, 10), "visual:private_email", "visual_model", Status.CANDIDATE),
        # Two overlapping unlabeled email masks -> 2 boxes, 1 component, union area 30x10 = 300 px.
        MaskDetail((100, 10, 20, 10), Category.EMAIL, "ocr_or_cache", Status.CANDIDATE),
        MaskDetail((110, 10, 20, 10), "visual:private_email", "visual_model", Status.CANDIDATE),
        # Diagonal-only neighbor at (130, 20) -> separate 4-connected component (10x10 = 100 px).
        MaskDetail((130, 20, 10, 10), "visual:private_email", "visual_model", Status.CANDIDATE),
    )
    row_email = {
        "suite": "screenleak",
        **evaluate_safe_output(
            _output(size, masks_email_frame, frame_id=1),
            size,
            golds_with_email,
            frame_id=1,
            complete_labels=False,
        ),
    }

    masks_clean_frame = (
        MaskDetail((20, 20, 30, 10), "visual:private_email", "visual_model", Status.CANDIDATE),
        MaskDetail((80, 20, 30, 10), "visual:private_person", "visual_model", Status.CANDIDATE),
    )
    row_clean = {
        "suite": "screenleak",
        **evaluate_safe_output(
            _output(size, masks_clean_frame, frame_id=2),
            size,
            (),
            frame_id=2,
            complete_labels=False,
        ),
    }

    assert row_email["complete_labels"] is False
    assert row_email["outside_gold_label"] == UNLABELED_AREA_LABEL
    assert row_email["extra_mask_pixels"] is None
    assert row_email["email_outside_gold"]["label"] == UNLABELED_AREA_LABEL
    assert row_email["email_outside_gold"]["unlabeled_boxes"] == 3
    assert row_email["email_outside_gold"]["unlabeled_boxes_by_origin"] == {"ocr_or_cache": 1, "visual_model": 2}
    assert row_email["email_outside_gold"]["unlabeled_components"] == 2
    assert row_email["email_outside_gold"]["outside_gold_pixels"] == 500

    assert row_clean["frame_bucket"] == "clean"
    assert row_clean["email_outside_gold"]["unlabeled_boxes"] == 1
    assert row_clean["email_outside_gold"]["unlabeled_components"] == 1
    assert row_clean["email_outside_gold"]["outside_gold_pixels"] == 300

    summary = summarize_evaluations([row_email, row_clean])
    assert summary["complete_labels"] is False
    assert summary["outside_gold_label"] == UNLABELED_AREA_LABEL
    assert summary["email_outside_gold"]["label"] == UNLABELED_AREA_LABEL
    by_type = summary["email_outside_gold"]["by_frame_type"]
    assert by_type["with_email"]["frames"] == 1 and by_type["with_email"]["outside_gold_pixels"] == 500
    assert by_type["with_email"]["unlabeled_boxes"] == 3 and by_type["with_email"]["unlabeled_components"] == 2
    assert by_type["clean"]["frames"] == 1 and by_type["clean"]["outside_gold_pixels"] == 300
    assert by_type["clean"]["unlabeled_boxes"] == 1 and by_type["clean"]["unlabeled_components"] == 1
    assert summary["email_outside_gold"]["all_published"]["outside_gold_pixels"] == 800
    assert summary["by_suite"]["screenleak"]["outside_gold_label"] == UNLABELED_AREA_LABEL

    # ScreenLeak can label sensitive types the SGI recognition evaluation does not score.
    annotated = evaluate_safe_output(_output(size, masks_clean_frame), size, (), frame_id=1,
                                     complete_labels=False, annotated_boxes=((20, 20, 30, 10),))
    assert annotated["frame_bucket"] == "other_sensitive"
    assert annotated["email_outside_gold"]["unlabeled_boxes"] == 0
    assert annotated["email_outside_gold"]["outside_gold_pixels"] == 0


def test_scroll_transition_and_same_coordinate_old_vs_new_gold():
    screen = SafeFrameManager(SOURCE, regional=replace(CONFIG, motion=True))
    image, texts = sample()
    assert submit(screen, 1, image, texts)
    old_gold = (Gold(Category.IBAN, "TR12000000A12B3456CDE78901", Status.VERIFIED, (texts[0].bounds,)),)

    move = (0, 34)
    moved = shifted(image, move)
    plan = screen.plan(moved)
    assert plan.shift == move and plan.reason == "motion"
    assert submit(screen, 2, moved, (), plan=plan)
    new_gold = (Gold(Category.IBAN, "TR12000000A12B3456CDE78901", Status.VERIFIED, (translate(texts[0].bounds, move),)),)

    transition = evaluate_gold_transition(screen.output(), SIZE, new_gold, old_gold, frame_id=2, approved=True)
    assert transition["published"] is True
    assert transition["gold"][0]["coverage_status"] == "full"
    assert transition["gold"][0]["mask_origins"] == ["ocr_or_cache"]
    assert transition["previous_gold"]["evaluated"] is True
    assert transition["previous_gold"]["origin_alone_proves_motion"] is False
    old_item = transition["previous_gold"]["items"][0]
    assert old_item["same_coordinate_as_new"] is False
    assert old_item["shared_with_new_pixels"] == 0
    assert old_item["exclusive_old_pixels"] == texts[0].bounds[2] * texts[0].bounds[3]
    assert old_item["exclusive_old_covered_pixels"] == 0

    # Same-coordinate old gold vs new gold: guarded carry-over is distinguished by origin and unpublished frame is blocked.
    same_box = (20, 20, 80, 16)
    email_old = (Gold(Category.EMAIL, "old@example.invalid", Status.CANDIDATE, (same_box,)),)
    email_new = (Gold(Category.EMAIL, "new@example.invalid", Status.CANDIDATE, (same_box,)),)
    guarded_out = _output(SIZE, (MaskDetail(same_box, Category.EMAIL, "guarded", Status.CANDIDATE),), frame_id=3)
    same_approved = evaluate_gold_transition(guarded_out, SIZE, email_new, email_old, frame_id=3, approved=True)
    assert same_approved["gold"][0]["mask_origins"] == ["guarded"]
    assert same_approved["previous_gold"]["same_coordinate_items"] == 1
    assert same_approved["previous_gold"]["items"][0]["same_coordinate_as_new"] is True
    assert same_approved["previous_gold"]["items"][0]["exclusive_old_pixels"] == 0

    same_rejected = evaluate_gold_transition(
        _output(SIZE, (MaskDetail(same_box, Category.EMAIL, "ocr_or_cache", Status.CANDIDATE),),
                frame_id=3, state=FrameState.FAILED, failure="Hassas alan kapsamı"),
        SIZE,
        email_new,
        email_old,
        frame_id=4,
        approved=False,
    )
    assert same_rejected["published"] is False
    assert same_rejected["unpublished_email_gold_count"] == 1
    assert same_rejected["previous_gold"]["evaluated"] is False


def test_cached_and_reused_latency_not_reported_as_e2e_and_output_is_anonymous():
    size = (160, 80)
    sentinel = "sentinel.secret.email@example.invalid"
    golds = (Gold(Category.EMAIL, sentinel, Status.CANDIDATE, ((10, 10, 40, 12),)),)
    masks = (MaskDetail((10, 10, 40, 12), Category.EMAIL, "ocr_or_cache", Status.CANDIDATE),)
    base_metrics = SafeMetrics(
        mask_count=1,
        detection_ms=1.5,
        mask_ms=0.5,
        production_ms=2.5,
        total_ms=3.0,
        update_ms=None,
        ocr_ms=20.0,
        visual_ms=10.0,
        field_ms=0.8,
        visual_reused=False,
    )
    output = _output(size, masks, frame_id=1, metrics=base_metrics)
    measured = evaluate_safe_output(output, size, golds, frame_id=1)

    cached_latency = extract_stage_latency(output, published=True, ocr_ms=20.0, visual_ms=10.0, cached_scan=True)
    assert cached_latency["end_to_end_valid"] is False
    assert cached_latency["e2e_ms"] is None
    assert cached_latency["ocr_ms"] == 20.0 and cached_latency["detection_ms"] == 1.5 and cached_latency["field_ms"] == 0.8

    reused_output = _output(size, masks, frame_id=2, metrics=replace(base_metrics, visual_reused=True))
    reused_latency = extract_stage_latency(reused_output, published=True, ocr_ms=20.0, visual_ms=0.2)
    assert reused_latency["end_to_end_valid"] is False and reused_latency["e2e_ms"] is None

    fresh_latency = extract_stage_latency(output, published=True, ocr_ms=20.0, visual_ms=10.0, cached_scan=False)
    assert fresh_latency["end_to_end_valid"] is True and fresh_latency["e2e_ms"] == 3.0

    row = {**measured, "stage_ms": cached_latency}
    summary = summarize_evaluations([row])
    assert summary["latency_ms"]["e2e_measured_frames"] == 0
    assert summary["latency_ms"]["e2e_mean"] is None
    assert summary["latency_ms"]["cached_or_reused_frames"] == 1
    assert summary["latency_ms"]["ocr_mean"] == 20.0

    assert sentinel not in repr(measured)
    assert sentinel not in repr(summary)
