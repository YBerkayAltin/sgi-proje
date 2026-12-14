"""Shared 2D geometric mask evaluation over published SafeOutput.masks."""
from collections import Counter
from collections.abc import Sequence
from statistics import fmean

import cv2
import numpy as np

from change_detection import Rectangle
from masking import require_box
from regional import region_view
from safe_frame import FrameState, MaskDetail, SafeOutput
from sensitive_rules import Category


EMAIL_MASK_CATEGORIES = frozenset({Category.EMAIL, "visual:private_email"})
UNLABELED_AREA_LABEL = "etiket dışı"
SYNTHETIC_OUTSIDE_LABEL = "gold dışı"
_FRAME_BUCKETS = ("with_email", "clean", "other_sensitive")
_LATENCY_KEYS = (
    "ocr_ms",
    "visual_ms",
    "detection_ms",
    "field_ms",
    "mask_ms",
    "production_ms",
    "motion_ms",
    "context_ocr_ms",
)


def is_email_mask(detail: MaskDetail) -> bool:
    return detail.category in EMAIL_MASK_CATEGORIES


def mask_category_name(detail: MaskDetail) -> str:
    return "manual" if detail.category is None else str(detail.category)


def union_grid(size: tuple[int, int], boxes: Sequence[Rectangle]) -> np.ndarray:
    """Build the exact 2D boolean union of integer rectangles inside size."""
    width, height = size
    grid = np.zeros((height, width), dtype=bool)
    for box in boxes:
        region_view(grid, require_box(box, size))[:] = True
    return grid


def intersecting_pixels_by(size, mask_items, pixels, key):
    boxes_by_key = {}
    for detail, box in mask_items:
        boxes_by_key.setdefault(key(detail), []).append(box)
    return {group: int(np.count_nonzero(union_grid(size, boxes) & pixels))
            for group, boxes in sorted(boxes_by_key.items())}


def is_published(output: SafeOutput, frame_id: int, *, approved: bool = True) -> bool:
    """Score only when the requested frame was approved and published."""
    return bool(approved) and output.state == FrameState.PROCESSED and output.frame_id == frame_id


def coverage_status(covered_pixels: int, total_pixels: int) -> str:
    if total_pixels <= 0 or covered_pixels <= 0:
        return "missed"
    if covered_pixels == total_pixels:
        return "full"
    return "partial"


def _unlabeled_component_count(mask_grid: np.ndarray, gold_grid: np.ndarray) -> tuple[int, int]:
    """Return (total_components, unlabeled_components) on the exact 2D union grid."""
    if not np.any(mask_grid):
        return 0, 0
    count, labels = cv2.connectedComponents(mask_grid.astype(np.uint8), connectivity=4)
    total = int(count - 1)
    if total <= 0:
        return 0, 0
    touched = set(np.unique(labels[gold_grid]).tolist())
    touched.discard(0)
    return total, total - len(touched)


def _coverage_bucket(entries: Sequence[dict], status_key: str = "coverage_status") -> dict:
    statuses = Counter(entry[status_key] for entry in entries)
    by_origin = Counter()
    by_origin_combo = Counter()
    for entry in entries:
        origins = entry["mask_origins"]
        for origin in origins:
            by_origin[origin] += 1
        by_origin_combo["+".join(origins) if origins else "none"] += 1
    return {
        "total": len(entries),
        "full": statuses["full"],
        "partial": statuses["partial"],
        "missed": statuses["missed"],
        "ocr_visual_pair": sum(1 for entry in entries if entry["ocr_visual_pair"]),
        "by_origin": dict(sorted(by_origin.items())),
        "by_origin_combo": dict(sorted(by_origin_combo.items())),
    }


def extract_stage_latency(
    output: SafeOutput,
    *,
    published: bool,
    ocr_ms: float | None = None,
    visual_ms: float | None = None,
    motion_ms: float | None = None,
    cached_scan: bool = False,
    shared_worker_overhead: bool = False,
) -> dict:
    """Preserve stage latencies from existing fields without calling cached runs end-to-end."""
    metrics = output.metrics if published else None
    visual_reused = bool(metrics.visual_reused) if metrics is not None else False
    end_to_end_valid = bool(
        published and metrics is not None and not cached_scan and not visual_reused and not shared_worker_overhead
    )
    return {
        "cached_scan": bool(cached_scan),
        "visual_reused": visual_reused,
        "shared_worker_overhead": bool(shared_worker_overhead),
        "end_to_end_valid": end_to_end_valid,
        "e2e_ms": metrics.total_ms if end_to_end_valid else None,
        "ocr_ms": ocr_ms if ocr_ms is not None else (metrics.ocr_ms if metrics is not None else None),
        "visual_ms": visual_ms if visual_ms is not None else (metrics.visual_ms if metrics is not None else None),
        "detection_ms": metrics.detection_ms if metrics is not None else None,
        "field_ms": metrics.field_ms if metrics is not None else None,
        "mask_ms": metrics.mask_ms if metrics is not None else None,
        "production_ms": metrics.production_ms if metrics is not None else None,
        "motion_ms": motion_ms if motion_ms is not None else (metrics.motion_ms if metrics is not None else None),
        "context_ocr_ms": metrics.context_ocr_ms if metrics is not None else None,
    }


def evaluate_safe_output(
    output: SafeOutput,
    size: tuple[int, int],
    gold: Sequence,
    *,
    frame_id: int,
    approved: bool = True,
    complete_labels: bool = True,
    annotated_boxes: Sequence[Rectangle] = (),
    ordinary_pixels: np.ndarray | None = None,
) -> dict:
    """Evaluate published SafeOutput.masks against gold boxes using exact 2D unions."""
    gold_count = len(gold)
    email_gold_count = sum(item.category == Category.EMAIL for item in gold)
    if email_gold_count:
        frame_bucket = "with_email"
    else:
        frame_bucket = "other_sensitive" if gold_count or annotated_boxes else "clean"
    outside_label = SYNTHETIC_OUTSIDE_LABEL if complete_labels else UNLABELED_AREA_LABEL
    published = is_published(output, frame_id, approved=approved)

    if not published:
        return {
            "published": False,
            "frame_id": frame_id,
            "published_frame_id": output.frame_id,
            "state": str(output.state),
            "failure": output.failure,
            "complete_labels": complete_labels,
            "outside_gold_label": outside_label,
            "frame_bucket": frame_bucket,
            "gold_count": gold_count,
            "email_gold_count": email_gold_count,
            "unpublished_gold_count": gold_count,
            "unpublished_email_gold_count": email_gold_count,
            "masks_total": None,
            "masks_by_origin": {},
            "masks_by_category": {},
            "email_masks_by_origin": {},
            "gold": [],
            "all_gold_coverage": None,
            "email_coverage": None,
            "email_only_coverage": None,
            "email_outside_gold": None,
            "all_masks_outside_gold_pixels": None,
            "ordinary_pixels_masked": None,
            "ordinary_pixels_by_category": {},
            "extra_mask_pixels": None,
        }

    mask_items = [(detail, require_box(detail.bounds, size)) for detail in output.masks]
    all_masks_grid = union_grid(size, [box for _, box in mask_items])
    email_mask_items = [(detail, box) for detail, box in mask_items if is_email_mask(detail)]
    email_mask_grid = union_grid(size, [box for _, box in email_mask_items])

    all_gold_grid = union_grid(size, annotated_boxes)
    gold_rows = []
    for item in gold:
        gold_grid = union_grid(size, item.boxes)
        all_gold_grid |= gold_grid
        total_pixels = int(np.count_nonzero(gold_grid))
        covered_pixels = int(np.count_nonzero(all_masks_grid & gold_grid))
        covered = covered_pixels / total_pixels if total_pixels else 0.0
        touching = [detail for detail, box in mask_items if np.any(region_view(gold_grid, box))]
        origins = sorted({detail.origin for detail in touching})
        categories = sorted({mask_category_name(detail) for detail in touching})
        pair_origins = {detail.origin for detail in touching
                        if item.category != Category.EMAIL or is_email_mask(detail)}
        gold_rows.append({
            "category": item.category,
            "covered": covered,
            "coverage_status": coverage_status(covered_pixels, total_pixels),
            "covered_pixels": covered_pixels,
            "total_pixels": total_pixels,
            "mask_origins": origins,
            "mask_categories": categories,
            "touching_mask_count": len(touching),
            "ocr_visual_pair": {"ocr_or_cache", "visual_model"} <= pair_origins,
        })
        if item.category == Category.EMAIL:
            email_pixels = int(np.count_nonzero(email_mask_grid & gold_grid))
            gold_rows[-1].update(email_only_covered_pixels=email_pixels,
                                 email_only_status=coverage_status(email_pixels, total_pixels))

    email_rows = [entry for entry in gold_rows if entry["category"] == Category.EMAIL]
    email_components, unlabeled_components = _unlabeled_component_count(email_mask_grid, all_gold_grid)
    unlabeled_boxes = [detail for detail, box in email_mask_items if not np.any(region_view(all_gold_grid, box))]
    email_outside_pixels = int(np.count_nonzero(email_mask_grid & ~all_gold_grid))
    email_union_pixels = int(np.count_nonzero(email_mask_grid))
    all_outside_pixels = int(np.count_nonzero(all_masks_grid & ~all_gold_grid))
    outside_by_origin = intersecting_pixels_by(size, email_mask_items, ~all_gold_grid, lambda detail: detail.origin)
    ordinary = ordinary_pixels & ~all_gold_grid if ordinary_pixels is not None else None

    return {
        "published": True,
        "frame_id": frame_id,
        "published_frame_id": output.frame_id,
        "state": str(output.state),
        "failure": output.failure,
        "complete_labels": complete_labels,
        "outside_gold_label": outside_label,
        "frame_bucket": frame_bucket,
        "gold_count": gold_count,
        "email_gold_count": email_gold_count,
        "unpublished_gold_count": 0,
        "unpublished_email_gold_count": 0,
        "masks_total": len(mask_items),
        "masks_by_origin": dict(sorted(Counter(detail.origin for detail, _ in mask_items).items())),
        "masks_by_category": dict(sorted(Counter(mask_category_name(detail) for detail, _ in mask_items).items())),
        "email_masks_by_origin": dict(sorted(Counter(detail.origin for detail, _ in email_mask_items).items())),
        "gold": gold_rows,
        "all_gold_coverage": _coverage_bucket(gold_rows),
        "email_coverage": _coverage_bucket(email_rows),
        "email_only_coverage": _coverage_bucket(email_rows, "email_only_status"),
        "email_outside_gold": {
            "label": outside_label,
            "complete_labels": complete_labels,
            "frame_bucket": frame_bucket,
            "email_mask_boxes": len(email_mask_items),
            "email_mask_components": email_components,
            "unlabeled_boxes": len(unlabeled_boxes),
            "unlabeled_boxes_by_origin": dict(sorted(Counter(detail.origin for detail in unlabeled_boxes).items())),
            "unlabeled_components": unlabeled_components,
            "outside_gold_pixels": email_outside_pixels,
            "outside_gold_pixels_by_origin": outside_by_origin,
            "email_mask_union_pixels": email_union_pixels,
        },
        "all_masks_outside_gold_pixels": all_outside_pixels,
        "ordinary_pixels_masked": int(np.count_nonzero(all_masks_grid & ordinary)) if ordinary is not None else None,
        "ordinary_pixels_by_category": (intersecting_pixels_by(size, mask_items, ordinary, mask_category_name)
                                        if ordinary is not None else {}),
        "extra_mask_pixels": all_outside_pixels if complete_labels else None,
    }


def evaluate_gold_transition(
    output: SafeOutput,
    size: tuple[int, int],
    current_gold: Sequence,
    previous_gold: Sequence = (),
    *,
    frame_id: int,
    approved: bool = True,
    complete_labels: bool = True,
) -> dict:
    """Evaluate current gold and separate overlapping/exclusive previous-gold coverage."""
    current = evaluate_safe_output(
        output,
        size,
        current_gold,
        frame_id=frame_id,
        approved=approved,
        complete_labels=complete_labels,
    )
    if not previous_gold:
        current["previous_gold"] = None
        return current

    if not current["published"]:
        current["previous_gold"] = {
            "evaluated": False,
            "published": False,
            "gold_count": len(previous_gold),
            "email_gold_count": sum(item.category == Category.EMAIL for item in previous_gold),
            "origin_alone_proves_motion": False,
            "items": [],
        }
        return current

    previous = evaluate_safe_output(
        output,
        size,
        previous_gold,
        frame_id=frame_id,
        approved=approved,
        complete_labels=complete_labels,
    )
    mask_items = [(detail, require_box(detail.bounds, size)) for detail in output.masks]
    all_masks_grid = union_grid(size, [box for _, box in mask_items])
    new_gold_grid = union_grid(size, [box for item in current_gold for box in item.boxes])

    items = []
    exclusive_origin_counts = Counter()
    exclusive_total_pixels = 0
    exclusive_covered_total = 0
    same_coordinate_items = 0

    for old_item, old_eval in zip(previous_gold, previous["gold"], strict=True):
        old_grid = union_grid(size, old_item.boxes)
        shared_grid = old_grid & new_gold_grid
        exclusive_grid = old_grid & ~new_gold_grid
        shared_pixels = int(np.count_nonzero(shared_grid))
        shared_covered = int(np.count_nonzero(all_masks_grid & shared_grid))
        exclusive_pixels = int(np.count_nonzero(exclusive_grid))
        exclusive_covered = int(np.count_nonzero(all_masks_grid & exclusive_grid))
        shared_origins = sorted({
            detail.origin for detail, box in mask_items
            if shared_pixels and np.any(region_view(shared_grid, box))
        })
        exclusive_origins = sorted({
            detail.origin for detail, box in mask_items
            if exclusive_pixels and np.any(region_view(exclusive_grid, box))
        })
        for origin in exclusive_origins:
            exclusive_origin_counts[origin] += 1
        same_coords = shared_pixels == old_eval["total_pixels"] and shared_pixels > 0
        same_coordinate_items += int(same_coords)
        exclusive_total_pixels += exclusive_pixels
        exclusive_covered_total += exclusive_covered
        items.append({
            **old_eval,
            "same_coordinate_as_new": same_coords,
            "shared_with_new_pixels": shared_pixels,
            "shared_covered_pixels": shared_covered,
            "shared_mask_origins": shared_origins,
            "exclusive_old_pixels": exclusive_pixels,
            "exclusive_old_covered_pixels": exclusive_covered,
            "exclusive_old_covered": (exclusive_covered / exclusive_pixels) if exclusive_pixels else None,
            "exclusive_old_coverage_status": (
                coverage_status(exclusive_covered, exclusive_pixels) if exclusive_pixels else None
            ),
            "exclusive_old_mask_origins": exclusive_origins,
        })

    current["previous_gold"] = {
        "evaluated": True,
        "published": True,
        "gold_count": previous["gold_count"],
        "email_gold_count": previous["email_gold_count"],
        "all_gold_coverage": previous["all_gold_coverage"],
        "email_coverage": previous["email_coverage"],
        "same_coordinate_items": same_coordinate_items,
        "exclusive_old_total_pixels": exclusive_total_pixels,
        "exclusive_old_covered_pixels": exclusive_covered_total,
        "exclusive_old_items_by_origin": dict(sorted(exclusive_origin_counts.items())),
        "origin_alone_proves_motion": False,
        "items": items,
    }
    return current


def _merge_coverage(rows: Sequence[dict], key: str) -> dict:
    totals = Counter()
    by_origin = Counter()
    by_origin_combo = Counter()
    for row in rows:
        bucket = row.get(key)
        if not bucket:
            continue
        for field in ("total", "full", "partial", "missed", "ocr_visual_pair"):
            totals[field] += bucket[field]
        by_origin.update(bucket["by_origin"])
        by_origin_combo.update(bucket["by_origin_combo"])
    return {
        "total": totals["total"],
        "full": totals["full"],
        "partial": totals["partial"],
        "missed": totals["missed"],
        "ocr_visual_pair": totals["ocr_visual_pair"],
        "by_origin": dict(sorted(by_origin.items())),
        "by_origin_combo": dict(sorted(by_origin_combo.items())),
    }


def _merge_email_outside(rows: Sequence[dict]) -> dict:
    totals = Counter()
    by_origin = Counter()
    outside_pixels_by_origin = Counter()
    frames = 0
    for row in rows:
        outside = row.get("email_outside_gold")
        if not outside:
            continue
        frames += 1
        for field in (
            "email_mask_boxes",
            "email_mask_components",
            "unlabeled_boxes",
            "unlabeled_components",
            "outside_gold_pixels",
            "email_mask_union_pixels",
        ):
            totals[field] += outside[field]
        by_origin.update(outside["unlabeled_boxes_by_origin"])
        outside_pixels_by_origin.update(outside["outside_gold_pixels_by_origin"])
    return {
        "frames": frames,
        "email_mask_boxes": totals["email_mask_boxes"],
        "email_mask_components": totals["email_mask_components"],
        "unlabeled_boxes": totals["unlabeled_boxes"],
        "unlabeled_boxes_by_origin": dict(sorted(by_origin.items())),
        "unlabeled_components": totals["unlabeled_components"],
        "outside_gold_pixels": totals["outside_gold_pixels"],
        "outside_gold_pixels_by_origin": dict(sorted(outside_pixels_by_origin.items())),
        "email_mask_union_pixels": totals["email_mask_union_pixels"],
    }


def _summarize_latency(rows: Sequence[dict]) -> dict | None:
    entries = [row["stage_ms"] for row in rows if row.get("stage_ms") is not None]
    if not entries:
        return None
    e2e = [item["e2e_ms"] for item in entries if item["end_to_end_valid"] and item["e2e_ms"] is not None]
    cached_or_reused = sum(
        1 for row in rows
        if row.get("published") and row.get("stage_ms") is not None
        and (row["stage_ms"]["cached_scan"] or row["stage_ms"]["visual_reused"] or row["stage_ms"]["shared_worker_overhead"])
    )
    summary = {
        "e2e_measured_frames": len(e2e),
        "cached_or_reused_frames": cached_or_reused,
        "e2e_mean": round(fmean(e2e), 3) if e2e else None,
    }
    for key in _LATENCY_KEYS:
        values = [item[key] for item in entries if item.get(key) is not None]
        summary[f"{key.removesuffix('_ms')}_mean"] = round(fmean(values), 3) if values else None
    return summary


def summarize_evaluations(rows: Sequence[dict], *, include_suites: bool = True) -> dict:
    """Produce anonymous aggregate counts, source breakdowns, and latency summaries."""
    published_rows = [row for row in rows if row["published"]]
    unpublished_rows = [row for row in rows if not row["published"] and row.get("mode") != "unchanged"]
    complete_labels = all(row["complete_labels"] for row in rows) if rows else True
    outside_label = SYNTHETIC_OUTSIDE_LABEL if complete_labels else UNLABELED_AREA_LABEL

    masks_by_origin = Counter()
    masks_by_category = Counter()
    email_masks_by_origin = Counter()
    masks_total = 0
    for row in published_rows:
        masks_total += row["masks_total"] or 0
        masks_by_origin.update(row.get("masks_by_origin", {}))
        masks_by_category.update(row.get("masks_by_category", {}))
        email_masks_by_origin.update(row.get("email_masks_by_origin", {}))

    summary = {
        "frames": len(rows),
        "published_frames": len(published_rows),
        "unpublished_frames": len(unpublished_rows),
        "skipped_unchanged": len(rows) - len(published_rows) - len(unpublished_rows),
        "unpublished_by_reason": dict(Counter(row.get("failure") or row.get("mode") or "unknown"
                                             for row in unpublished_rows)),
        "unpublished_gold": sum(row["unpublished_gold_count"] for row in unpublished_rows),
        "unpublished_email_gold": sum(row["unpublished_email_gold_count"] for row in unpublished_rows),
        "complete_labels": complete_labels,
        "outside_gold_label": outside_label,
        "masks_total": masks_total,
        "masks_by_origin": dict(sorted(masks_by_origin.items())),
        "masks_by_category": dict(sorted(masks_by_category.items())),
        "email_masks_by_origin": dict(sorted(email_masks_by_origin.items())),
        "email_coverage": _merge_coverage(published_rows, "email_coverage"),
        "email_only_coverage": _merge_coverage(published_rows, "email_only_coverage"),
        "all_gold_coverage": _merge_coverage(published_rows, "all_gold_coverage"),
        "email_outside_gold": {
            "label": outside_label,
            "complete_labels": complete_labels,
            "all_published": _merge_email_outside(published_rows),
            "by_frame_type": {
                bucket: _merge_email_outside([row for row in published_rows if row["frame_bucket"] == bucket])
                for bucket in _FRAME_BUCKETS
            },
        },
    }

    latency = _summarize_latency(rows)
    if latency is not None:
        summary["latency_ms"] = latency
    ordinary_counts = [row["ordinary_pixels_masked"] for row in published_rows
                       if row.get("ordinary_pixels_masked") is not None]
    if ordinary_counts:
        summary["ordinary_pixels_masked"] = sum(ordinary_counts)
        ordinary_by_category = Counter()
        for row in published_rows:
            ordinary_by_category.update(row.get("ordinary_pixels_by_category", {}))
        summary["ordinary_pixels_by_category"] = dict(sorted(ordinary_by_category.items()))

    transitions = [row for row in published_rows if row.get("previous_gold") and row["previous_gold"]["evaluated"]]
    if transitions:
        old_origin_counts = Counter()
        for row in transitions:
            old_origin_counts.update(row["previous_gold"]["exclusive_old_items_by_origin"])
        summary["previous_gold_transition"] = {
            "transitions": len(transitions),
            "same_coordinate_items": sum(row["previous_gold"]["same_coordinate_items"] for row in transitions),
            "exclusive_old_total_pixels": sum(
                row["previous_gold"]["exclusive_old_total_pixels"] for row in transitions
            ),
            "exclusive_old_covered_pixels": sum(
                row["previous_gold"]["exclusive_old_covered_pixels"] for row in transitions
            ),
            "exclusive_old_items_by_origin": dict(sorted(old_origin_counts.items())),
            "motion_reused_frames": sum(
                1 for row in published_rows
                if row.get("motion_evidence") and row["motion_evidence"]["motion_reused"]
            ),
            "origin_alone_proves_motion": False,
        }

    if include_suites:
        suites = {}
        for row in rows:
            suite = row.get("suite")
            if suite is not None:
                suites.setdefault(suite, []).append(row)
        if suites:
            summary["by_suite"] = {
                suite: summarize_evaluations(group, include_suites=False)
                for suite, group in sorted(suites.items())
            }

    return summary
