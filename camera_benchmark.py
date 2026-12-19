"""Repeatable headless Phase 3 comparison benchmark: SAM2+YOLO baseline vs experimental lighter candidates.

No GUI, physical camera, active window capture, user data, or virtual camera.
Evaluates real local ONNX CUDA models (`yoloe_privacy_seg.onnx`, `yolo11n_seg.onnx`) and official
Meta SAM 2.1 Tiny (`sam2.1_hiera_tiny.pt`) on public open-use fixtures and derived fail-closed stress clips.
"""
from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import fmean, median, quantiles
import tempfile
from time import perf_counter

import cv2
import numpy as np

from camera_candidates import (
    HybridSam2RefreshConfig,
    HybridYoloSam2Tracker,
    YoloInstancePersonTracker,
    YoloInstanceTrackerConfig,
    validate_fresh_mask,
)
from camera_demo import (
    DEFAULT_OPEN_SAMPLES,
    DEFAULT_OPEN_VIDEOS,
    _FaultInjectingRealYoloWrapper,
    _build_derived_bystander_approach_sequence,
    _build_derived_occlusion_and_swap_sequence,
    _mask_centroid,
    _mask_iou,
    _nvidia_memory_mib,
    _read_video_frames,
    _sha256_file,
)
from camera_privacy import (
    CAMERA_PRIORITY_CLASSES,
    CameraFrameState,
    CameraPrivacyConfig,
    CameraPrivacySession,
)
from masking import boxes_to_mask
from sam2_tracker import (
    SAM2_TINY_CHECKPOINT,
    Sam2TinyTracker,
    TrackResult,
    TrackStatus,
    TrackerPrompt,
    probe_sam2_tiny,
)
from visual_yolo import (
    YOLO_CLASSES,
    YOLO_META,
    YOLO_MODEL,
    YOLO_MODEL_DIR,
    YoloDetector,
    YoloHit,
    YoloResult,
    _merge_qr_hits,
    detect_qr_codes,
)


COCO80_TO_PRIVACY: dict[str, str] = {
    "coco_0": "person",
    "coco_62": "screen",      # COCO 'tv' (partial proxy only)
    "coco_63": "laptop",
    "coco_67": "cell_phone",
}


class _CocoPrivacyYoloAdapter:
    """Thin benchmark adapter mapping COCO-80 yolo11n_seg detections into the privacy subset.

    Explicitly documents reduced security coverage: NO native face, credit_card, id_card, or qr_code!
    """

    is_real_model = True

    def __init__(self, model_path: Path, device: str = "cuda") -> None:
        self._inner = YoloDetector(model_path, meta=None, device=device)
        self._inner.classes = tuple(f"coco_{i}" for i in range(80))
        self.model_path = model_path
        self.providers = self._inner.session.get_providers()
        self.native_privacy_classes = ("person", "cell_phone", "laptop", "screen")
        self.missing_privacy_classes = ("face", "credit_card", "id_card", "qr_code")

    @property
    def _last_input(self):
        return self._inner._last_input

    @_last_input.setter
    def _last_input(self, value) -> None:
        self._inner._last_input = value

    def scan(
        self,
        frame_id: int,
        image: np.ndarray,
        *,
        include_masks: bool = True,
        qr_fallback: bool = True,
    ) -> YoloResult:
        started = perf_counter()
        raw = self._inner.scan(frame_id, image, include_masks=include_masks, qr_fallback=False)
        if raw.error is not None:
            return raw
        mapped: list[YoloHit] = []
        for hit in raw.hits:
            privacy_label = COCO80_TO_PRIVACY.get(hit.label)
            if privacy_label is None:
                continue
            mapped.append(YoloHit(hit.bounds, privacy_label, hit.score, hit.mask))
        hits = tuple(mapped)
        if qr_fallback:
            hits = _merge_qr_hits(hits, detect_qr_codes(image))
        elapsed_ms = (perf_counter() - started) * 1000.0
        # Keep mapped hits visible to drift telemetry helper.
        self._last_mapped_hits = hits
        return YoloResult(frame_id, raw.size, hits, elapsed_ms=elapsed_ms, reused=raw.reused)


def _distribution(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0, "mean_ms": 0.0, "fps_mean": 0.0, "fps_p95": 0.0}
    ordered = sorted(values)
    p95 = quantiles(ordered, n=20, method="inclusive")[18] if len(ordered) > 1 else ordered[0]
    mean = fmean(ordered)
    return {
        "n": len(ordered),
        "p50_ms": round(median(ordered), 3),
        "p95_ms": round(p95, 3),
        "max_ms": round(ordered[-1], 3),
        "mean_ms": round(mean, 3),
        "fps_mean": round(1000.0 / mean, 2) if mean > 0 else 0.0,
        "fps_p95": round(1000.0 / p95, 2) if p95 > 0 else 0.0,
    }


def _make_qr_on_person_frame(base_frame: np.ndarray, person_box: tuple[int, int, int, int]) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Paste a sharp synthetic QR code directly on top of the selected person."""
    frame = base_frame.copy()
    px, py, pw, ph = person_box
    qr_size = max(48, min(84, pw // 2, ph // 2))
    qr_raw = cv2.QRCodeEncoder_create().encode("https://example.invalid/sgi-camera-priority-qr")
    qr_scaled = cv2.resize(qr_raw, (qr_size, qr_size), interpolation=cv2.INTER_NEAREST)
    qr_bgr = cv2.cvtColor(qr_scaled, cv2.COLOR_GRAY2BGR)
    qx = max(0, min(frame.shape[1] - qr_size, px + (pw - qr_size) // 2))
    qy = max(0, min(frame.shape[0] - qr_size, py + (ph - qr_size) // 2))
    frame[qy:qy + qr_size, qx:qx + qr_size] = qr_bgr
    return frame, (qx, qy, qr_size, qr_size)


def _build_short_gap_and_instant_swap_sequences(
    pose_frames: list[np.ndarray],
    bus_image: np.ndarray,
    detector: YoloDetector,
) -> tuple[list[np.ndarray], list[np.ndarray], tuple[int, int, int, int]]:
    """Build two additional swap stress clips:
    1) Brief 2-frame occlusion gap (< max_unconfirmed_frames=5) then different real person (single-candidate trap).
    2) Zero-frame gap instant substitution of a different real person into the same region.
    """
    full_occl, box = _build_derived_occlusion_and_swap_sequence(pose_frames, bus_image, detector)
    # full_occl has 1..12 normal (idx 0..11), 13..20 occluded (idx 12..19), 21..28 different person (idx 20..27)
    brief_gap = list(full_occl[:8]) + list(full_occl[12:14]) + list(full_occl[20:28])  # 8 + 2 + 8 = 18 frames
    instant_swap = list(full_occl[:8]) + list(full_occl[20:28])  # 8 + 8 = 16 frames
    return brief_gap, instant_swap, box


def _evaluate_video_sequence(
    *,
    name: str,
    frames: list[np.ndarray],
    detector,
    tracker,
    initial_box: tuple[int, int, int, int],
    config: CameraPrivacyConfig,
    save_dir: Path | None = None,
    candidate_id: str = "",
) -> dict:
    import torch

    height, width = frames[0].shape[:2]
    size = (width, height)
    tracker.reset()
    session = CameraPrivacySession(size, detector, tracker, config)

    yolo_times: list[float] = []
    tracker_times: list[float] = []
    mask_times: list[float] = []
    total_times: list[float] = []
    scores: list[float] = []
    state_counts: dict[str, int] = {}
    reason_counts: dict[str, int] = {}
    bystander_counts: list[int] = []
    tracker_yolo_ious: list[float] = []
    centroid_offsets_px: list[float] = []
    target_areas: list[int] = []
    peak_vram = _nvidia_memory_mib()

    for idx, frame in enumerate(frames, start=1):
        detector._last_input = None
        if idx == 1:
            out = session.select_target(idx, frame, TrackerPrompt(box=initial_box))
        else:
            out = session.process_frame(idx, frame)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        state_key = str(out.state)
        state_counts[state_key] = state_counts.get(state_key, 0) + 1
        reason_counts[out.reason] = reason_counts.get(out.reason, 0) + 1
        yolo_times.append(out.metrics.yolo_ms)
        tracker_times.append(out.metrics.tracker_ms)
        mask_times.append(out.metrics.mask_ms)
        total_times.append(out.metrics.total_ms)
        if out.metrics.tracker_score > 0:
            scores.append(out.metrics.tracker_score)

        if out.state == CameraFrameState.PROTECTED:
            bystander_counts.append(out.metrics.bystander_count)
            target_areas.append(out.metrics.target_area_px)
            t_mask = getattr(tracker, "_last_mask", None)
            if t_mask is not None:
                if hasattr(detector, "_last_mapped_hits"):
                    yolo_hits = detector._last_mapped_hits
                else:
                    cached = detector._last_input
                    yolo_hits = cached[4] if cached is not None else ()
                best_iou = 0.0
                best_offset = None
                t_center = _mask_centroid(t_mask)
                for hit in yolo_hits:
                    if hit.label != "person":
                        continue
                    pm = hit.mask if (hit.mask is not None and np.any(hit.mask)) else boxes_to_mask((hit.bounds,), size)
                    iou = _mask_iou(t_mask, pm)
                    if iou > best_iou:
                        best_iou = iou
                        p_center = _mask_centroid(pm)
                        if t_center is not None and p_center is not None:
                            best_offset = float(np.hypot(t_center[0] - p_center[0], t_center[1] - p_center[1]))
                if best_iou > 0:
                    tracker_yolo_ious.append(best_iou)
                if best_offset is not None:
                    centroid_offsets_px.append(best_offset)

        if save_dir is not None and idx in (1, len(frames) // 2, len(frames)):
            cv2.imwrite(str(save_dir / f"{candidate_id}_{name}_f{idx:03d}_{out.state}_{out.reason}.png"), out.image)

        if idx % 20 == 0:
            snap = _nvidia_memory_mib()
            if snap and (peak_vram is None or snap["used_mib"] > peak_vram["used_mib"]):
                peak_vram = snap

    early_n = min(10, len(tracker_yolo_ious))
    area_min = min(target_areas) if target_areas else 0
    area_start = target_areas[0] if target_areas else 0
    area_end = target_areas[-1] if target_areas else 0
    drift = {
        "protected_frames": state_counts.get("protected", 0),
        "opaque_frames": state_counts.get("opaque_safe", 0),
        "tracker_vs_yolo_iou_early_mean": round(fmean(tracker_yolo_ious[:early_n]), 4) if early_n else None,
        "tracker_vs_yolo_iou_late_mean": round(fmean(tracker_yolo_ious[-early_n:]), 4) if early_n else None,
        "tracker_vs_yolo_iou_min": round(min(tracker_yolo_ious), 4) if tracker_yolo_ious else None,
        "centroid_offset_px_mean": round(fmean(centroid_offsets_px), 2) if centroid_offsets_px else None,
        "centroid_offset_px_max": round(max(centroid_offsets_px), 2) if centroid_offsets_px else None,
        "target_area_start_px": area_start,
        "target_area_end_px": area_end,
        "target_area_min_px": area_min,
        "target_area_end_over_start": round(area_end / area_start, 3) if area_start > 0 else None,
        "target_area_min_over_start": round(area_min / area_start, 3) if area_start > 0 else None,
    }
    refresh_meta = None
    if isinstance(tracker, HybridYoloSam2Tracker):
        refresh_meta = {
            "sam2_refresh_count": tracker.refresh_count,
            "sam2_refresh_frames": list(tracker.refresh_frames),
            "sam2_refresh_timing": _distribution(tracker.sam2_refresh_times_ms) if tracker.sam2_refresh_times_ms else None,
            "stale_mask_rejections": tracker.stale_mask_rejections,
        }
    return {
        "sequence": name,
        "resolution": [width, height],
        "frames": len(frames),
        "states": state_counts,
        "reasons": reason_counts,
        "avg_bystanders_on_protected": round(fmean(bystander_counts), 2) if bystander_counts else 0.0,
        "tracker_score": {
            "min": round(min(scores), 4) if scores else 0.0,
            "median": round(median(scores), 4) if scores else 0.0,
            "max": round(max(scores), 4) if scores else 0.0,
        },
        "timing": {
            "yolo": _distribution(yolo_times),
            "tracker": _distribution(tracker_times),
            "mask": _distribution(mask_times),
            "total": _distribution(total_times),
        },
        "temporal_drift": drift,
        "refresh_telemetry": refresh_meta,
        "vram_peak": peak_vram,
    }


def _evaluate_swap_clip(
    *,
    name: str,
    frames: list[np.ndarray],
    phases: list[str],
    initial_box: tuple[int, int, int, int],
    detector,
    tracker,
    config: CameraPrivacyConfig,
) -> dict:
    size = frames[0].shape[1::-1]
    tracker.reset()
    session = CameraPrivacySession(size, detector, tracker, config)
    trace = []
    for idx, (fr, phase) in enumerate(zip(frames, phases), start=1):
        detector._last_input = None
        out = session.select_target(idx, fr, TrackerPrompt(box=initial_box)) if idx == 1 else session.process_frame(idx, fr)
        trace.append({
            "frame_id": idx,
            "phase": phase,
            "state": str(out.state),
            "opaque": out.opaque,
            "reason": out.reason,
            "diagnostic": getattr(tracker, "last_diagnostic_reason", None),
            "target_selected": session.target_selected,
            "score": round(out.metrics.tracker_score, 4),
        })
    swap_rows = [r for r in trace if r["phase"] == "different_person_swap"]
    occl_rows = [r for r in trace if r["phase"] == "occluded"]
    norm_rows = [r for r in trace if r["phase"] == "normal"]
    return {
        "sequence": name,
        "normal_protected": sum(1 for r in norm_rows if not r["opaque"]),
        "normal_total": len(norm_rows),
        "occluded_opaque": sum(1 for r in occl_rows if r["opaque"]),
        "occluded_total": len(occl_rows),
        "swap_blocked_opaque": sum(1 for r in swap_rows if r["opaque"]),
        "swap_leaked_protected": sum(1 for r in swap_rows if not r["opaque"]),
        "swap_total": len(swap_rows),
        "reselect_triggered": any(not r["target_selected"] for r in trace),
        "swap_reasons": sorted({r["reason"] for r in swap_rows}),
        "swap_diagnostics": sorted({r["diagnostic"] for r in swap_rows if r["diagnostic"]}),
    }


def _evaluate_bystander_approach(
    *,
    frames: list[np.ndarray],
    initial_box: tuple[int, int, int, int],
    detector,
    tracker,
    config: CameraPrivacyConfig,
) -> dict:
    size = frames[0].shape[1::-1]
    tracker.reset()
    session = CameraPrivacySession(size, detector, tracker, config)
    trace = []
    for idx, fr in enumerate(frames, start=1):
        detector._last_input = None
        out = session.select_target(idx, fr, TrackerPrompt(box=initial_box)) if idx == 1 else session.process_frame(idx, fr)
        trace.append({
            "frame_id": idx,
            "state": str(out.state),
            "opaque": out.opaque,
            "reason": out.reason,
            "bystanders": out.metrics.bystander_count,
        })
    return {
        "frames": len(trace),
        "protected_disjoint_frames": sum(1 for r in trace if not r["opaque"]),
        "opaque_overlap_frames": sum(1 for r in trace if r["opaque"]),
        "final_frame_opaque": trace[-1]["opaque"],
        "final_frame_reason": trace[-1]["reason"],
    }


def _evaluate_priority_qr_and_faults(
    *,
    pose_frames: list[np.ndarray],
    initial_box: tuple[int, int, int, int],
    detector,
    tracker,
    config: CameraPrivacyConfig,
    save_dir: Path | None = None,
    candidate_id: str = "",
) -> dict:
    size = pose_frames[0].shape[1::-1]
    qr_frame, qr_box = _make_qr_on_person_frame(pose_frames[0], initial_box)
    tracker.reset()
    session = CameraPrivacySession(size, detector, tracker, config)
    detector._last_input = None
    out_qr = session.select_target(1, qr_frame, TrackerPrompt(box=initial_box))
    qx, qy, qw, qh = qr_box
    qr_region_out = out_qr.image[qy:qy + qh, qx:qx + qw]
    qr_region_raw = qr_frame[qy:qy + qh, qx:qx + qw]
    qr_completely_opaque_black = bool(np.all(qr_region_out == 0))
    qr_modified = not np.array_equal(qr_region_out, qr_region_raw)
    qr_detected = "priority:qr_code" in out_qr.protected_labels
    if save_dir is not None:
        cv2.imwrite(str(save_dir / f"{candidate_id}_priority_qr_{out_qr.state}.png"), out_qr.image)

    # Detector fault injection (yolo_error on f3, yolo_empty on f4) + stale frame replay (f4 repeated)
    tracker.reset()
    fault_wrapper = _FaultInjectingRealYoloWrapper(detector, error_frames={3}, empty_frames={4})
    fault_session = CameraPrivacySession(size, fault_wrapper, tracker, config)
    f1 = fault_session.select_target(1, pose_frames[0], TrackerPrompt(box=initial_box))
    f2 = fault_session.process_frame(2, pose_frames[1])
    f3 = fault_session.process_frame(3, pose_frames[2])
    f4 = fault_session.process_frame(4, pose_frames[3])
    f4_stale = fault_session.process_frame(4, pose_frames[4])

    # Explicit stale-mask check via validate_fresh_mask
    sample_mask = boxes_to_mask((initial_box,), size)
    stale_ok, stale_reason, _ = validate_fresh_mask(1, 2, sample_mask, size)
    fresh_ok, fresh_reason, _ = validate_fresh_mask(2, 2, sample_mask, size)

    return {
        "priority_qr": {
            "state": str(out_qr.state),
            "opaque_whole_frame": out_qr.opaque,
            "qr_detected_by_pipeline": qr_detected,
            "qr_region_obscured": qr_modified,
            "qr_region_solid_opaque": qr_completely_opaque_black,
            "protected_labels": list(out_qr.protected_labels),
        },
        "faults": {
            "f1_state": str(f1.state),
            "f2_state": str(f2.state),
            "f3_yolo_error_opaque": f3.opaque and f3.reason == "yolo_error",
            "f4_yolo_empty_opaque": f4.opaque and f4.reason in ("yolo_person_unconfirmed", "track_lost"),
            "f4_stale_frame_opaque": f4_stale.opaque and f4_stale.reason == "stale_frame",
            "stale_mask_guard_rejected": (not stale_ok) and stale_reason == "stale_mask_frame_mismatch",
            "fresh_mask_guard_accepted": fresh_ok and fresh_reason is None,
        },
    }


def _audit_model_security_scope(
    yoloe: YoloDetector,
    yolo11n: _CocoPrivacyYoloAdapter | None,
    bus_image: np.ndarray,
    zidane_image: np.ndarray,
    pose_frame0: np.ndarray,
    pose_box: tuple[int, int, int, int],
) -> dict:
    qr_frame, _ = _make_qr_on_person_frame(pose_frame0, pose_box)
    probes = [
        ("bus.jpg", bus_image),
        ("zidane.jpg", zidane_image),
        ("pose_with_synthetic_qr", qr_frame),
    ]

    def _run_probe(det, qr_fallback: bool) -> dict:
        out = {}
        for pname, img in probes:
            det._last_input = None
            res = det.scan(1, img, include_masks=True, qr_fallback=qr_fallback)
            counts: dict[str, int] = {}
            for h in res.hits:
                counts[h.label] = counts.get(h.label, 0) + 1
            out[pname] = counts
        return out

    scope: dict = {
        "target_privacy_classes": list(YOLO_CLASSES),
        "priority_classes": sorted(CAMERA_PRIORITY_CLASSES),
        "models": {
            "yoloe_privacy_seg.onnx": {
                "file_bytes": YOLO_MODEL.stat().st_size,
                "native_classes": list(yoloe.classes),
                "missing_privacy_classes": [],
                "coverage_ratio": "8/8 (100% of SGI privacy schema; subject to detector recall/false negatives)",
                "probes_qr_fallback_on": _run_probe(yoloe, True),
                "probes_qr_fallback_off": _run_probe(yoloe, False),
            }
        },
    }
    if yolo11n is not None:
        scope["models"]["yolo11n_seg.onnx"] = {
            "file_bytes": yolo11n.model_path.stat().st_size,
            "native_classes": list(yolo11n.native_privacy_classes),
            "missing_privacy_classes": list(yolo11n.missing_privacy_classes),
            "coverage_ratio": "4/8 native (MISSING face, credit_card, id_card, qr_code; 'tv' is only partial proxy for screen)",
            "probes_qr_fallback_on": _run_probe(yolo11n, True),
            "probes_qr_fallback_off": _run_probe(yolo11n, False),
        }
    return scope


def run_comparison_benchmark(
    *,
    device: str = "cuda",
    save_dir: Path | None = None,
) -> dict:
    sam2_status = probe_sam2_tiny(SAM2_TINY_CHECKPOINT, device=device)
    if not sam2_status.available:
        return {"status": "blocked_missing_sam2", "reason": sam2_status.reason}
    if not YOLO_MODEL.is_file():
        return {"status": "blocked_missing_yolo", "model": str(YOLO_MODEL)}

    import torch

    pose_frames = _read_video_frames(DEFAULT_OPEN_VIDEOS["pose_single"])
    crowd_frames = _read_video_frames(DEFAULT_OPEN_VIDEOS["crowd_multi"])
    bus_image = cv2.imread(str(DEFAULT_OPEN_SAMPLES[0]), cv2.IMREAD_COLOR)
    zidane_image = cv2.imread(str(DEFAULT_OPEN_SAMPLES[1]), cv2.IMREAD_COLOR)
    if not pose_frames or not crowd_frames or bus_image is None or zidane_image is None:
        return {"status": "blocked_missing_open_samples"}

    vram_before = _nvidia_memory_mib()
    yoloe = YoloDetector(YOLO_MODEL, meta=YOLO_META, device=device)
    vram_after_yoloe = _nvidia_memory_mib()
    sam2 = Sam2TinyTracker(SAM2_TINY_CHECKPOINT, device=device)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    vram_after_sam2 = _nvidia_memory_mib()

    yolo11n_path = YOLO_MODEL_DIR / "yolo11n_seg.onnx"
    yolo11n = _CocoPrivacyYoloAdapter(yolo11n_path, device=device) if yolo11n_path.is_file() else None

    # Identify exact initial boxes from first frame of each public fixture using YOLOE.
    def _first_person_boxes(frames: list[np.ndarray]) -> list[tuple[int, int, int, int]]:
        yoloe._last_input = None
        scan = yoloe.scan(1, frames[0], include_masks=True, qr_fallback=False)
        ps = sorted(
            [h for h in scan.hits if h.label == "person"],
            key=lambda h: h.bounds[2] * h.bounds[3],
            reverse=True,
        )
        return [p.bounds for p in ps]

    pose_boxes = _first_person_boxes(pose_frames)
    crowd_boxes = _first_person_boxes(crowd_frames)
    pose_box0 = pose_boxes[0]
    crowd_box0 = crowd_boxes[0]
    crowd_box1 = crowd_boxes[1]
    crowd_box3 = crowd_boxes[3]

    # Build derived stress sequences once for exact apples-to-apples replay across all candidates.
    prolonged_frames, swap_box = _build_derived_occlusion_and_swap_sequence(pose_frames, bus_image, yoloe)
    prolonged_phases = ["normal"] * 12 + ["occluded"] * 8 + ["different_person_swap"] * 8
    brief_frames, instant_frames, _ = _build_short_gap_and_instant_swap_sequences(pose_frames, bus_image, yoloe)
    brief_phases = ["normal"] * 8 + ["occluded"] * 2 + ["different_person_swap"] * 8
    instant_phases = ["normal"] * 8 + ["different_person_swap"] * 8
    approach_frames, approach_box = _build_derived_bystander_approach_sequence(bus_image, yoloe)

    # Warmup real CUDA engines before timed runs.
    for _ in range(5):
        yoloe._last_input = None
        yoloe.scan(1, pose_frames[0], include_masks=True, qr_fallback=False)
        sam2.reset()
        sam2.select_target(1, pose_frames[0], TrackerPrompt(box=pose_box0))
        sam2.track(2, pose_frames[1])
        if yolo11n is not None:
            yolo11n._last_input = None
            yolo11n.scan(1, pose_frames[0], include_masks=True, qr_fallback=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    # Security scope audit
    security_scope = _audit_model_security_scope(yoloe, yolo11n, bus_image, zidane_image, pose_frames[0], pose_box0)

    # Define candidates to benchmark head-to-head
    candidates: list[dict] = [
        {
            "id": "baseline_sam2_every_frame",
            "label": "Baseline: SAM 2.1 Tiny every frame + YOLOE (production default)",
            "experimental": False,
            "detector_name": "yoloe_privacy_seg.onnx",
            "detector": yoloe,
            "tracker_factory": lambda: sam2,
            "config": CameraPrivacyConfig(
                style="blur",
                mask_dilation=4,
                priority_dilation=4,
                qr_fallback=True,
                max_unconfirmed_frames=5,
            ),
        },
        {
            "id": "exp_yolo_instance_qr_on",
            "label": "Experimental A1: Per-frame YOLO instance mask + verified guards (YOLOE, qr_fallback=True, opaque priority)",
            "experimental": True,
            "detector_name": "yoloe_privacy_seg.onnx",
            "detector": yoloe,
            "tracker_factory": lambda: YoloInstancePersonTracker(YoloInstanceTrackerConfig(), is_real_model=True),
            "config": CameraPrivacyConfig(
                style="blur",
                priority_style="solid",
                mask_dilation=4,
                priority_dilation=4,
                qr_fallback=True,
                max_unconfirmed_frames=5,
            ),
        },
        {
            "id": "exp_yolo_instance_qr_off",
            "label": "Experimental A2: Per-frame YOLO instance mask + verified guards (YOLOE, qr_fallback=False, opaque priority)",
            "experimental": True,
            "detector_name": "yoloe_privacy_seg.onnx",
            "detector": yoloe,
            "tracker_factory": lambda: YoloInstancePersonTracker(YoloInstanceTrackerConfig(), is_real_model=True),
            "config": CameraPrivacyConfig(
                style="blur",
                priority_style="solid",
                mask_dilation=4,
                priority_dilation=4,
                qr_fallback=False,
                max_unconfirmed_frames=5,
            ),
        },
        {
            "id": "exp_hybrid_sam2_enroll_only",
            "label": "Experimental B1: YOLO-primary + controlled SAM2 enroll/anomaly refresh (interval=0, YOLOE, qr_fallback=True)",
            "experimental": True,
            "detector_name": "yoloe_privacy_seg.onnx",
            "detector": yoloe,
            "tracker_factory": lambda: HybridYoloSam2Tracker(
                sam2,
                yolo_config=YoloInstanceTrackerConfig(),
                refresh_config=HybridSam2RefreshConfig(refresh_on_enroll=True, refresh_interval=0),
                is_real_model=True,
            ),
            "config": CameraPrivacyConfig(
                style="blur",
                priority_style="solid",
                mask_dilation=4,
                priority_dilation=4,
                qr_fallback=True,
                max_unconfirmed_frames=5,
            ),
        },
        {
            "id": "exp_hybrid_sam2_refresh_30",
            "label": "Experimental B2: YOLO-primary + controlled SAM2 periodic refresh every 30 frames (YOLOE, qr_fallback=True)",
            "experimental": True,
            "detector_name": "yoloe_privacy_seg.onnx",
            "detector": yoloe,
            "tracker_factory": lambda: HybridYoloSam2Tracker(
                sam2,
                yolo_config=YoloInstanceTrackerConfig(),
                refresh_config=HybridSam2RefreshConfig(refresh_on_enroll=True, refresh_interval=30),
                is_real_model=True,
            ),
            "config": CameraPrivacyConfig(
                style="blur",
                priority_style="solid",
                mask_dilation=4,
                priority_dilation=4,
                qr_fallback=True,
                max_unconfirmed_frames=5,
            ),
        },
        {
            "id": "exp_hybrid_sam2_refresh_15",
            "label": "Experimental B3: YOLO-primary + controlled SAM2 periodic refresh every 15 frames (YOLOE, qr_fallback=True)",
            "experimental": True,
            "detector_name": "yoloe_privacy_seg.onnx",
            "detector": yoloe,
            "tracker_factory": lambda: HybridYoloSam2Tracker(
                sam2,
                yolo_config=YoloInstanceTrackerConfig(),
                refresh_config=HybridSam2RefreshConfig(refresh_on_enroll=True, refresh_interval=15),
                is_real_model=True,
            ),
            "config": CameraPrivacyConfig(
                style="blur",
                priority_style="solid",
                mask_dilation=4,
                priority_dilation=4,
                qr_fallback=True,
                max_unconfirmed_frames=5,
            ),
        },
    ]

    if yolo11n is not None:
        candidates.append({
            "id": "scope_ref_yolo11n_seg_qr_on",
            "label": "Detector Scope Comparison ONLY: YOLO11n-seg (REDUCED 4/8 privacy classes) + verified guards (qr_fallback=True)",
            "experimental": True,
            "detector_name": "yolo11n_seg.onnx",
            "detector": yolo11n,
            "tracker_factory": lambda: YoloInstancePersonTracker(YoloInstanceTrackerConfig(), is_real_model=True),
            "config": CameraPrivacyConfig(
                style="blur",
                priority_style="solid",
                mask_dilation=4,
                priority_dilation=4,
                qr_fallback=True,
                max_unconfirmed_frames=5,
            ),
        })

    results_by_candidate: dict[str, dict] = {}
    for spec in candidates:
        cid = spec["id"]
        det = spec["detector"]
        cfg = spec["config"]
        save_this = save_dir if cid in ("baseline_sam2_every_frame", "exp_yolo_instance_qr_on", "exp_hybrid_sam2_refresh_30") else None

        pose_rep = _evaluate_video_sequence(
            name="open_video_pose_single",
            frames=pose_frames,
            detector=det,
            tracker=spec["tracker_factory"](),
            initial_box=pose_box0,
            config=cfg,
            save_dir=save_this,
            candidate_id=cid,
        )
        crowd_fg_rep = _evaluate_video_sequence(
            name="open_video_crowd_foreground",
            frames=crowd_frames,
            detector=det,
            tracker=spec["tracker_factory"](),
            initial_box=crowd_box0,
            config=cfg,
            save_dir=save_this,
            candidate_id=cid,
        )
        crowd_drift_rep = _evaluate_video_sequence(
            name="open_video_crowd_drift_rank1",
            frames=crowd_frames,
            detector=det,
            tracker=spec["tracker_factory"](),
            initial_box=crowd_box1,
            config=cfg,
            save_dir=save_this,
            candidate_id=cid,
        )
        crowd_overlap_rep = _evaluate_video_sequence(
            name="open_video_crowd_overlap_rank3",
            frames=crowd_frames,
            detector=det,
            tracker=spec["tracker_factory"](),
            initial_box=crowd_box3,
            config=cfg,
            save_dir=None,
            candidate_id=cid,
        )

        # Safety stress replays
        prolonged_rep = _evaluate_swap_clip(
            name="stress_prolonged_occlusion_swap",
            frames=prolonged_frames,
            phases=prolonged_phases,
            initial_box=swap_box,
            detector=det,
            tracker=spec["tracker_factory"](),
            config=cfg,
        )
        brief_rep = _evaluate_swap_clip(
            name="stress_brief_gap_single_candidate_swap",
            frames=brief_frames,
            phases=brief_phases,
            initial_box=swap_box,
            detector=det,
            tracker=spec["tracker_factory"](),
            config=cfg,
        )
        instant_rep = _evaluate_swap_clip(
            name="stress_instant_substitution_zero_gap",
            frames=instant_frames,
            phases=instant_phases,
            initial_box=swap_box,
            detector=det,
            tracker=spec["tracker_factory"](),
            config=cfg,
        )
        approach_rep = _evaluate_bystander_approach(
            frames=approach_frames,
            initial_box=approach_box,
            detector=det,
            tracker=spec["tracker_factory"](),
            config=cfg,
        )
        priority_fault_rep = _evaluate_priority_qr_and_faults(
            pose_frames=pose_frames,
            initial_box=pose_box0,
            detector=det,
            tracker=spec["tracker_factory"](),
            config=cfg,
            save_dir=save_this,
            candidate_id=cid,
        )

        results_by_candidate[cid] = {
            "id": cid,
            "label": spec["label"],
            "experimental": spec["experimental"],
            "detector": spec["detector_name"],
            "qr_fallback": cfg.qr_fallback,
            "style": cfg.style,
            "priority_style": cfg.priority_style,
            "videos": {
                "open_video_pose_single": pose_rep,
                "open_video_crowd_foreground": crowd_fg_rep,
                "open_video_crowd_drift_rank1": crowd_drift_rep,
                "open_video_crowd_overlap_rank3": crowd_overlap_rep,
            },
            "safety_stress": {
                "stress_prolonged_occlusion_swap": prolonged_rep,
                "stress_brief_gap_single_candidate_swap": brief_rep,
                "stress_instant_substitution_zero_gap": instant_rep,
                "stress_bystander_approach_overlap": approach_rep,
                "stress_priority_qr_and_faults": priority_fault_rep,
            },
        }

    torch_vram = (
        {
            "max_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
            "max_reserved_mib": round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1),
        }
        if torch.cuda.is_available()
        else None
    )
    vram_end = _nvidia_memory_mib()

    return {
        "status": "ok",
        "benchmark_kind": "headless_phase3_lighter_candidate_comparison",
        "production_default_changed": False,
        "environment": {
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "yoloe_model": str(YOLO_MODEL),
            "yoloe_providers": yoloe.session.get_providers(),
            "sam2_checkpoint": str(SAM2_TINY_CHECKPOINT),
            "sam2_checkpoint_sha256": _sha256_file(SAM2_TINY_CHECKPOINT),
            "yolo11n_model": str(yolo11n_path) if yolo11n is not None else None,
        },
        "vram": {
            "before_init": vram_before,
            "after_yoloe_init": vram_after_yoloe,
            "after_sam2_init": vram_after_sam2,
            "after_benchmark": vram_end,
            "torch_cuda": torch_vram,
        },
        "security_scope": security_scope,
        "candidates": results_by_candidate,
    }


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    default_dir = Path(tempfile.gettempdir()) / "sgi_phase3_lighter_bench_20261215"
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--out-dir", type=Path, default=default_dir)
    parser.add_argument("--save-frames", action="store_true")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    save_dir = (out_dir / "frames") if args.save_frames else None

    payload = run_comparison_benchmark(device=args.device, save_dir=save_dir)
    json_path = out_dir / "results.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Benchmark JSON saved: {json_path}")

    if payload.get("status") != "ok":
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 1

    print("\n=== SUMMARY (640x360) ===")
    header = f"{'Candidate':30s} | {'Pose FPS (p50/p95)':22s} | {'Crowd0 FPS (p50/p95)':22s} | {'Drift1 end/start':16s} | {'Swap(P/B/I) leak':16s}"
    print(header)
    print("-" * len(header))
    for cid, c in payload["candidates"].items():
        p = c["videos"]["open_video_pose_single"]["timing"]["total"]
        c0 = c["videos"]["open_video_crowd_foreground"]["timing"]["total"]
        d1 = c["videos"]["open_video_crowd_drift_rank1"]["temporal_drift"]
        sp = c["safety_stress"]["stress_prolonged_occlusion_swap"]["swap_leaked_protected"]
        sb = c["safety_stress"]["stress_brief_gap_single_candidate_swap"]["swap_leaked_protected"]
        si = c["safety_stress"]["stress_instant_substitution_zero_gap"]["swap_leaked_protected"]
        print(
            f"{cid:30s} | {p['fps_mean']:5.1f} ({p['p50_ms']:5.1f}/{p['p95_ms']:5.1f}ms) | "
            f"{c0['fps_mean']:5.1f} ({c0['p50_ms']:5.1f}/{c0['p95_ms']:5.1f}ms) | "
            f"{str(d1['target_area_end_over_start']):>6s} (op={d1['opaque_frames']:2d}) | "
            f"{sp}/{sb}/{si}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
