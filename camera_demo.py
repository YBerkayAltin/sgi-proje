"""Headless Phase 3 camera privacy CLI demo and real-vs-fixture measurement tool.

Uses lossless in-memory synthetic frames or non-user open-use local sample images.
No physical camera, active GUI, real desktop capture, user data, or virtual camera.
Clearly separates real model/runtime status and timings from synthetic fixture runs.
"""
from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
from statistics import fmean, median, quantiles
import subprocess
from time import perf_counter

import cv2
import numpy as np

from camera_privacy import (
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
from visual_yolo import YOLO_META, YOLO_MODEL, YoloDetector, YoloHit, YoloResult


DEFAULT_OPEN_SAMPLES: tuple[Path, ...] = (
    Path(__file__).resolve().parent / "misc/YOLO_Uygulamalar_Ogrenci/YOLO_Uygulamalar_Ogrenci/ornekler/bus.jpg",
    Path(__file__).resolve().parent / "misc/YOLO_Uygulamalar_Ogrenci/YOLO_Uygulamalar_Ogrenci/ornekler/zidane.jpg",
)
DEFAULT_OPEN_VIDEOS: dict[str, Path] = {
    "pose_single": Path(__file__).resolve().parent / "misc/YOLO_Uygulamalar_Ogrenci/YOLO_Uygulamalar_Ogrenci/ornekler/solution_ci_pose_demo.mp4",
    "crowd_multi": Path(__file__).resolve().parent / "misc/YOLO_Uygulamalar_Ogrenci/YOLO_Uygulamalar_Ogrenci/ornekler/solutions_ci_demo.mp4",
}


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _nvidia_memory_mib() -> dict | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
    except Exception:
        return None
    if not out:
        return None
    parts = [part.strip() for part in out.splitlines()[0].split(",")]
    if len(parts) != 3:
        return None
    return {"gpu_name": parts[0], "used_mib": int(parts[1]), "total_mib": int(parts[2])}


def _distribution(values: list[float]) -> dict:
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
    }


def _probe_yolo(model: Path = YOLO_MODEL, device: str = "cuda") -> dict:
    if not model.is_file():
        return {
            "backend": "yolo_onnx",
            "available": False,
            "real_model": True,
            "model": str(model),
            "device": device,
            "reason": f"Yerel YOLO ONNX dosyası eksik: {model}",
        }
    try:
        detector = YoloDetector(model, meta=YOLO_META, device=device)
        providers = detector.session.get_providers()
        return {
            "backend": "yolo_onnx",
            "available": True,
            "real_model": True,
            "model": str(model),
            "device": device,
            "providers": providers,
            "classes": list(detector.classes),
            "reason": "Yerel YOLO ONNX oturumu hazır.",
        }
    except Exception as exc:
        return {
            "backend": "yolo_onnx",
            "available": False,
            "real_model": True,
            "model": str(model),
            "device": device,
            "reason": f"YOLO oturumu açılamadı: {type(exc).__name__}: {exc}",
        }


def probe_backends(device: str = "cuda") -> dict:
    sam2_status = probe_sam2_tiny(SAM2_TINY_CHECKPOINT, device=device)
    sam2_dict = asdict(sam2_status)
    sam2_dict["checkpoint"] = str(sam2_status.checkpoint) if sam2_status.checkpoint is not None else None
    sam2_dict["missing"] = list(sam2_status.missing)
    return {
        "yolo": _probe_yolo(YOLO_MODEL, device=device),
        "sam2_tiny": sam2_dict,
    }


class _SyntheticScriptedDetector:
    """Explicitly non-real fixture detector for deterministic headless scenarios."""

    is_real_model = False

    def __init__(self, script: dict[int, YoloResult]) -> None:
        self._script = script

    def scan(self, frame_id: int, image: np.ndarray, *, include_masks: bool = True, qr_fallback: bool = True) -> YoloResult:
        return self._script[frame_id]


class _SyntheticScriptedTracker:
    """Explicitly non-real fixture tracker for deterministic headless scenarios."""

    backend_name = "synthetic_fixture_tracker"
    is_real_model = False

    def __init__(self, script: dict[int, TrackResult]) -> None:
        self._script = script

    def select_target(self, frame_id: int, image: np.ndarray, prompt: TrackerPrompt) -> TrackResult:
        return self._script[frame_id]

    def track(self, frame_id: int, image: np.ndarray) -> TrackResult:
        return self._script[frame_id]

    def reset(self) -> None:
        pass


class _SingleSampleFixtureTracker:
    """Explicitly non-real fixture tracker seeded from one verified mask for real-YOLO photo checks."""

    backend_name = "synthetic_fixture_static_mask"
    is_real_model = False

    def __init__(self, target_mask: np.ndarray, score: float = 0.96) -> None:
        self._mask = np.array(target_mask, dtype=np.bool_, copy=True)
        self._mask.setflags(write=False)
        self._score = float(score)

    def select_target(self, frame_id: int, image: np.ndarray, prompt: TrackerPrompt) -> TrackResult:
        return TrackResult(
            frame_id=frame_id,
            size=image.shape[1::-1],
            status=TrackStatus.TRACKED,
            mask=self._mask,
            score=self._score,
            elapsed_ms=0.05,
            backend=self.backend_name,
            real_model=False,
        )

    def track(self, frame_id: int, image: np.ndarray) -> TrackResult:
        return self.select_target(frame_id, image, TrackerPrompt(box=(0, 0, 1, 1)))

    def reset(self) -> None:
        pass


def _synthetic_frame(size: tuple[int, int], *, speaker_box, bystander_box=None, phone_box=None) -> np.ndarray:
    width, height = size
    frame = np.full((height, width, 3), (210, 215, 220), dtype=np.uint8)
    sx, sy, sw, sh = speaker_box
    cv2.rectangle(frame, (sx, sy), (sx + sw - 1, sy + sh - 1), (180, 140, 110), -1)
    if bystander_box is not None:
        bx, by, bw, bh = bystander_box
        cv2.rectangle(frame, (bx, by), (bx + bw - 1, by + bh - 1), (90, 110, 175), -1)
    if phone_box is not None:
        px, py, pw, ph = phone_box
        cv2.rectangle(frame, (px, py), (px + pw - 1, py + ph - 1), (40, 195, 70), -1)
    return frame


def run_synthetic_demo(*, save_dir: Path | None = None) -> dict:
    """Run deterministic lossless synthetic camera privacy scenarios (100% fixture, no real ML claim)."""
    size = (640, 360)
    speaker = (220, 60, 160, 240)
    bystander_far = (30, 70, 120, 220)
    bystander_overlap = (320, 70, 130, 220)
    phone_on_speaker = (260, 140, 56, 84)

    speaker_mask = boxes_to_mask((speaker,), size)
    speaker_mask.setflags(write=False)

    yolo_script = {
        1: YoloResult(1, size, (YoloHit(speaker, "person", 0.94, speaker_mask),)),
        2: YoloResult(2, size, (
            YoloHit(speaker, "person", 0.94, speaker_mask),
            YoloHit(bystander_far, "person", 0.91),
        )),
        3: YoloResult(3, size, (
            YoloHit(speaker, "person", 0.93, speaker_mask),
            YoloHit(phone_on_speaker, "cell_phone", 0.89),
        )),
        4: YoloResult(4, size, (
            YoloHit(speaker, "person", 0.92, speaker_mask),
            YoloHit(bystander_overlap, "person", 0.88),
        )),
        5: YoloResult(5, size, (YoloHit(speaker, "person", 0.90, speaker_mask),)),
        6: YoloResult(6, size, (YoloHit(speaker, "person", 0.94, speaker_mask),)),
        7: YoloResult(7, size, error="simulated_runtime_corruption"),
    }
    track_script = {
        1: TrackResult(1, size, TrackStatus.TRACKED, speaker_mask, 0.95, backend="synthetic_fixture_tracker", real_model=False),
        2: TrackResult(2, size, TrackStatus.TRACKED, speaker_mask, 0.94, backend="synthetic_fixture_tracker", real_model=False),
        3: TrackResult(3, size, TrackStatus.TRACKED, speaker_mask, 0.94, backend="synthetic_fixture_tracker", real_model=False),
        4: TrackResult(4, size, TrackStatus.TRACKED, speaker_mask, 0.92, backend="synthetic_fixture_tracker", real_model=False),
        5: TrackResult(5, size, TrackStatus.LOST, None, 0.0, backend="synthetic_fixture_tracker", real_model=False),
        6: TrackResult(6, size, TrackStatus.TRACKED, speaker_mask, 0.93, backend="synthetic_fixture_tracker", real_model=False),
        7: TrackResult(7, size, TrackStatus.TRACKED, speaker_mask, 0.93, backend="synthetic_fixture_tracker", real_model=False),
    }

    session = CameraPrivacySession(
        size,
        _SyntheticScriptedDetector(yolo_script),
        _SyntheticScriptedTracker(track_script),
        CameraPrivacyConfig(style="solid", mask_dilation=0, priority_dilation=0),
    )

    scenarios = [
        (1, "enroll_selected_person", _synthetic_frame(size, speaker_box=speaker), True),
        (2, "new_bystander_disjoint", _synthetic_frame(size, speaker_box=speaker, bystander_box=bystander_far), False),
        (3, "priority_phone_over_speaker", _synthetic_frame(size, speaker_box=speaker, phone_box=phone_on_speaker), False),
        (4, "bystander_overlap_fail_closed", _synthetic_frame(size, speaker_box=speaker, bystander_box=bystander_overlap), False),
        (5, "track_lost_fail_closed", _synthetic_frame(size, speaker_box=speaker), False),
        (6, "track_recovered", _synthetic_frame(size, speaker_box=speaker), False),
        (7, "corrupted_yolo_fail_closed", _synthetic_frame(size, speaker_box=speaker), False),
    ]

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for frame_id, name, frame, is_enroll in scenarios:
        out = (
            session.select_target(frame_id, frame, TrackerPrompt(box=speaker))
            if is_enroll
            else session.process_frame(frame_id, frame)
        )
        assert out.image.flags.owndata and not out.image.flags.writeable
        assert not np.shares_memory(out.image, frame)
        if save_dir is not None:
            cv2.imwrite(str(save_dir / f"synthetic_{frame_id:02d}_{name}.png"), out.image)
        records.append({
            "frame_id": frame_id,
            "scenario": name,
            "state": str(out.state),
            "opaque": out.opaque,
            "reason": out.reason,
            "masked_ratio": round(out.metrics.masked_ratio, 4),
            "priority_hits": out.metrics.priority_hit_count,
            "bystanders": out.metrics.bystander_count,
            "protected_labels": list(out.protected_labels),
            "yolo_real_model": out.metrics.yolo_real_model,
            "tracker_real_model": out.metrics.tracker_real_model,
            "tracker_backend": out.metrics.tracker_backend,
        })

    return {
        "mode": "synthetic",
        "real_model_used": False,
        "note": "Sentetik kayıpsız kareler ve sahte (fixture) dedektör/takipçi kullanıldı; gerçek model performansı ölçümü değildir.",
        "resolution": list(size),
        "scenarios": records,
    }


def run_real_yolo_demo(
    *,
    samples: list[Path],
    device: str = "cuda",
    iterations: int = 30,
    warmup: int = 5,
    require_real_sam2: bool = False,
    save_dir: Path | None = None,
) -> dict:
    """Run REAL local YOLO ONNX segmentation on open-use sample images + report SAM 2.1 Tiny status honestly."""
    sam2_status = probe_sam2_tiny(SAM2_TINY_CHECKPOINT, device=device)
    if require_real_sam2 and not sam2_status.available:
        return {
            "mode": "real-yolo",
            "status": "blocked_missing_sam2",
            "sam2_tiny": {
                "available": False,
                "executed": False,
                "missing": list(sam2_status.missing),
                "reason": sam2_status.reason,
                "official_source": sam2_status.official_source,
            },
        }

    detector = YoloDetector(YOLO_MODEL, meta=YOLO_META, device=device)
    providers = detector.session.get_providers()
    real_sam2_tracker = Sam2TinyTracker(SAM2_TINY_CHECKPOINT, device=device) if sam2_status.available else None

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    sample_reports = []
    for sample_path in samples:
        image = cv2.imread(str(sample_path), cv2.IMREAD_COLOR)
        if image is None:
            sample_reports.append({"sample": str(sample_path), "error": "okunamadı"})
            continue
        size = image.shape[1::-1]

        # Real YOLO ONNX segmentation inference on the open-use sample image.
        detector._last_input = None
        first_scan = detector.scan(1, image, include_masks=True, qr_fallback=True)

        # Warmup and timed real-model inference loop (invalidate cache each iteration).
        for i in range(warmup):
            detector._last_input = None
            detector.scan(10 + i, image, include_masks=True, qr_fallback=False)
        timings_ms: list[float] = []
        for i in range(iterations):
            detector._last_input = None
            t0 = perf_counter()
            detector.scan(100 + i, image, include_masks=True, qr_fallback=False)
            timings_ms.append((perf_counter() - t0) * 1000.0)

        person_hits = [h for h in first_scan.hits if h.label == "person"]
        label_counts: dict[str, int] = {}
        for h in first_scan.hits:
            label_counts[h.label] = label_counts.get(h.label, 0) + 1

        pipeline_check: dict
        if person_hits:
            chosen = max(person_hits, key=lambda h: h.score)
            if real_sam2_tracker is not None:
                real_sam2_tracker.reset()
                tracker = real_sam2_tracker
            else:
                chosen_mask = (
                    chosen.mask
                    if (chosen.mask is not None and np.any(chosen.mask))
                    else boxes_to_mask((chosen.bounds,), size)
                )
                tracker = _SingleSampleFixtureTracker(chosen_mask, score=chosen.score)
            session = CameraPrivacySession(
                size,
                detector,
                tracker,
                CameraPrivacyConfig(style="blur", mask_dilation=4, priority_dilation=4, feather=2),
            )
            detector._last_input = None
            out = session.select_target(1, image, TrackerPrompt(box=chosen.bounds))
            assert out.image.flags.owndata and not out.image.flags.writeable
            assert not np.shares_memory(out.image, image)
            if save_dir is not None:
                cv2.imwrite(str(save_dir / f"real_yolo_{sample_path.stem}_{out.state}.png"), out.image)
            pipeline_check = {
                "state": str(out.state),
                "opaque": out.opaque,
                "reason": out.reason,
                "masked_ratio": round(out.metrics.masked_ratio, 4),
                "bystanders": out.metrics.bystander_count,
                "priority_hits": out.metrics.priority_hit_count,
                "protected_labels": list(out.protected_labels),
                "yolo_real_model": out.metrics.yolo_real_model,
                "tracker_real_model": out.metrics.tracker_real_model,
                "tracker_backend": out.metrics.tracker_backend,
                "pipeline_total_ms": round(out.metrics.total_ms, 3),
                "mask_ms": round(out.metrics.mask_ms, 3),
            }
        else:
            pipeline_check = {"skipped": "örnek karede YOLO person tespiti yok"}

        sample_reports.append({
            "sample": sample_path.name,
            "resolution": list(size),
            "yolo_hits_by_label": label_counts,
            "yolo_real_timing": _distribution(timings_ms),
            "pipeline_check": pipeline_check,
        })

    real_sam2_executed = real_sam2_tracker is not None
    note = (
        "YOLO ONNX segmentasyonu ve resmi SAM 2.1 Tiny gerçek yerel ağırlıklarla çalıştırıldı."
        if real_sam2_executed
        else (
            "YOLO ONNX segmentasyonu gerçek yerel ağırlık ve CUDA/CPU oturumu ile çalıştırıldı. "
            "Resmi SAM 2.1 Tiny bu ortamda kurulu olmadığından çalıştırılmadı; boru hattı duman testi "
            "açıkça etiketli sentetik fixture takipçi ile yapıldı."
        )
    )
    return {
        "mode": "real-yolo",
        "real_yolo_executed": True,
        "yolo_model": YOLO_MODEL.name,
        "yolo_providers": providers,
        "real_sam2_executed": real_sam2_executed,
        "sam2_tiny_status": {
            "available": sam2_status.available,
            "missing": list(sam2_status.missing),
            "reason": sam2_status.reason,
            "official_source": sam2_status.official_source,
        },
        "note": note,
        "samples": sample_reports,
    }


def _mask_centroid(mask: np.ndarray) -> tuple[float, float] | None:
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def _mask_iou(first: np.ndarray, second: np.ndarray) -> float:
    inter = int(np.count_nonzero(first & second))
    if inter == 0:
        return 0.0
    union = int(np.count_nonzero(first | second))
    return inter / union if union > 0 else 0.0


def _read_video_frames(path: Path, max_frames: int | None = None) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
            if max_frames is not None and len(frames) >= max_frames:
                break
    finally:
        cap.release()
    return frames


def _evaluate_real_video_track(
    *,
    name: str,
    frames: list[np.ndarray],
    detector: YoloDetector,
    tracker: Sam2TinyTracker,
    person_rank: int = 0,
    config: CameraPrivacyConfig = CameraPrivacyConfig(style="blur", mask_dilation=4, priority_dilation=4),
    save_dir: Path | None = None,
) -> dict:
    """Track one real moving person across video frames with REAL YOLO + REAL SAM 2.1 Tiny."""
    import torch

    height, width = frames[0].shape[:2]
    size = (width, height)
    detector._last_input = None
    first_scan = detector.scan(1, frames[0], include_masks=True, qr_fallback=False)
    persons = sorted(
        [h for h in first_scan.hits if h.label == "person"],
        key=lambda h: h.bounds[2] * h.bounds[3],
        reverse=True,
    )
    if person_rank >= len(persons):
        return {"sequence": name, "error": f"person_rank={person_rank} mevcut değil (tespit={len(persons)})"}
    chosen = persons[person_rank]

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
    sam_yolo_ious: list[float] = []
    centroid_offsets_px: list[float] = []
    target_areas: list[int] = []
    peak_vram = _nvidia_memory_mib()

    for idx, frame in enumerate(frames, start=1):
        detector._last_input = None
        if idx == 1:
            out = session.select_target(idx, frame, TrackerPrompt(box=chosen.bounds))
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
            # Compare tracker mask directly against current YOLO best-matching person mask for drift telemetry.
            if tracker._last_mask is not None:
                cached = detector._last_input
                yolo_hits = cached[4] if cached is not None else ()
                best_iou = 0.0
                best_offset = None
                t_center = _mask_centroid(tracker._last_mask)
                for hit in yolo_hits:
                    if hit.label != "person":
                        continue
                    pm = hit.mask if (hit.mask is not None and np.any(hit.mask)) else boxes_to_mask((hit.bounds,), size)
                    iou = _mask_iou(tracker._last_mask, pm)
                    if iou > best_iou:
                        best_iou = iou
                        p_center = _mask_centroid(pm)
                        if t_center is not None and p_center is not None:
                            best_offset = float(np.hypot(t_center[0] - p_center[0], t_center[1] - p_center[1]))
                if best_iou > 0:
                    sam_yolo_ious.append(best_iou)
                if best_offset is not None:
                    centroid_offsets_px.append(best_offset)

        if save_dir is not None and idx in (1, len(frames) // 2, len(frames)):
            cv2.imwrite(str(save_dir / f"{name}_f{idx:03d}_{out.state}_{out.reason}.png"), out.image)

        if idx % 15 == 0:
            snap = _nvidia_memory_mib()
            if snap and (peak_vram is None or snap["used_mib"] > peak_vram["used_mib"]):
                peak_vram = snap

    early_n = min(10, len(sam_yolo_ious))
    drift_summary = {
        "protected_frames": state_counts.get("protected", 0),
        "opaque_frames": state_counts.get("opaque_safe", 0),
        "sam_vs_yolo_iou_early_mean": round(fmean(sam_yolo_ious[:early_n]), 4) if early_n else None,
        "sam_vs_yolo_iou_late_mean": round(fmean(sam_yolo_ious[-early_n:]), 4) if early_n else None,
        "sam_vs_yolo_iou_min": round(min(sam_yolo_ious), 4) if sam_yolo_ious else None,
        "centroid_offset_px_mean": round(fmean(centroid_offsets_px), 2) if centroid_offsets_px else None,
        "centroid_offset_px_max": round(max(centroid_offsets_px), 2) if centroid_offsets_px else None,
        "target_area_start_px": target_areas[0] if target_areas else 0,
        "target_area_end_px": target_areas[-1] if target_areas else 0,
        "target_area_end_over_start": (
            round(target_areas[-1] / target_areas[0], 3) if target_areas and target_areas[0] > 0 else None
        ),
    }

    return {
        "sequence": name,
        "resolution": [width, height],
        "frames": len(frames),
        "person_rank": person_rank,
        "initial_box": list(chosen.bounds),
        "real_models": {"yolo": True, "sam2": True},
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
            "sam2": _distribution(tracker_times),
            "mask": _distribution(mask_times),
            "total": _distribution(total_times),
        },
        "temporal_drift": drift_summary,
        "vram_peak": peak_vram,
    }


def _build_derived_occlusion_and_swap_sequence(
    pose_frames: list[np.ndarray],
    bus_image: np.ndarray,
    detector: YoloDetector,
) -> tuple[list[np.ndarray], tuple[int, int, int, int]]:
    """Build a 28-frame lossless clip: 12 normal moving frames, 8 full occlusion frames, 8 different-person swap frames."""
    frames_in = pose_frames[:28]
    height, width = frames_in[0].shape[:2]

    # Extract a real person crop from bus.jpg to paste after prolonged occlusion (identity-swap pressure).
    detector._last_input = None
    bus_scan = detector.scan(1, bus_image, include_masks=False, qr_fallback=False)
    bus_person = max([h for h in bus_scan.hits if h.label == "person"], key=lambda h: h.bounds[2] * h.bounds[3])
    bx, by, bw, bh = bus_person.bounds
    crop = bus_image[by:by + bh, bx:bx + bw]

    detector._last_input = None
    first_pose_scan = detector.scan(1, frames_in[0], include_masks=False, qr_fallback=False)
    pose_person = max([h for h in first_pose_scan.hits if h.label == "person"], key=lambda h: h.score)
    px, py, pw, ph = pose_person.bounds

    # Scale bus person cleanly into the pose region height while keeping natural aspect ratio.
    target_h = min(height - 20, max(160, ph + 70))
    target_w = max(60, int(round(crop.shape[1] * (target_h / crop.shape[0]))))
    resized_other = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_AREA)
    paste_x = max(0, min(width - target_w, px + (pw - target_w) // 2))
    paste_y = max(0, min(height - target_h, py + (ph - target_h) // 2))

    seq: list[np.ndarray] = []
    for idx, src in enumerate(frames_in, start=1):
        fr = src.copy()
        if 13 <= idx <= 20:
            # Neutral flat occluder over the person area -> triggers track_lost & auto-reset after 5 frames.
            fr[max(0, py - 30):min(height, py + ph + 60), max(0, px - 30):min(width, px + pw + 30)] = (176, 180, 184)
        elif idx >= 21:
            # Replace background with flat neutral wall and place a DIFFERENT real person in the same spot.
            fr[:] = (176, 180, 184)
            shift = (idx - 21) * 2
            x0 = max(0, min(width - target_w, paste_x + shift))
            fr[paste_y:paste_y + target_h, x0:x0 + target_w] = resized_other
        seq.append(fr)
    return seq, pose_person.bounds


def _build_derived_bystander_approach_sequence(
    bus_image: np.ndarray,
    detector: YoloDetector,
) -> tuple[list[np.ndarray], tuple[int, int, int, int]]:
    """Build a 14-frame 640x360 lossless sequence where a real second person approaches and overlaps the selected person."""
    detector._last_input = None
    scan = detector.scan(1, bus_image, include_masks=False, qr_fallback=False)
    persons = sorted(
        [h for h in scan.hits if h.label == "person"],
        key=lambda h: h.bounds[2] * h.bounds[3],
        reverse=True,
    )
    p1_box = persons[0].bounds
    p2_box = persons[1].bounds
    c1 = bus_image[p1_box[1]:p1_box[1] + p1_box[3], p1_box[0]:p1_box[0] + p1_box[2]]
    c2 = bus_image[p2_box[1]:p2_box[1] + p2_box[3], p2_box[0]:p2_box[0] + p2_box[2]]

    width, height = 640, 360
    h1 = 260
    w1 = max(60, int(round(c1.shape[1] * (h1 / c1.shape[0]))))
    h2 = 240
    w2 = max(60, int(round(c2.shape[1] * (h2 / c2.shape[0]))))
    r1 = cv2.resize(c1, (w1, h1), interpolation=cv2.INTER_AREA)
    r2 = cv2.resize(c2, (w2, h2), interpolation=cv2.INTER_AREA)

    x1, y1 = 110, 60
    y2 = 75
    frames: list[np.ndarray] = []
    # Bystander starts far right (disjoint) and steps leftward by 32 px/frame until overlapping selected person.
    for step in range(14):
        canvas = np.full((height, width, 3), (208, 212, 216), dtype=np.uint8)
        canvas[y1:y1 + h1, x1:x1 + w1] = r1
        x2 = max(x1 + 10, width - w2 - 12 - step * 32)
        canvas[y2:y2 + h2, x2:x2 + w2] = r2
        frames.append(canvas)
    return frames, (x1, y1, w1, h1)


class _FaultInjectingRealYoloWrapper:
    """Thin wrapper over REAL YoloDetector that injects targeted fail/missing frames to verify fail-closed."""

    is_real_model = True

    def __init__(self, real_detector: YoloDetector, *, error_frames: set[int], empty_frames: set[int]) -> None:
        self._inner = real_detector
        self._error_frames = error_frames
        self._empty_frames = empty_frames

    def scan(self, frame_id: int, image: np.ndarray, *, include_masks: bool = True, qr_fallback: bool = True) -> YoloResult:
        if frame_id in self._error_frames:
            return YoloResult(frame_id, image.shape[1::-1], error="injected_detector_failure")
        if frame_id in self._empty_frames:
            return YoloResult(frame_id, image.shape[1::-1], hits=())
        self._inner._last_input = None
        return self._inner.scan(frame_id, image, include_masks=include_masks, qr_fallback=qr_fallback)


def run_real_sequence_demo(
    *,
    device: str = "cuda",
    save_dir: Path | None = None,
) -> dict:
    """Run REAL Meta SAM 2.1 Tiny + REAL YOLO ONNX CUDA on moving open-use & derived stress sequences."""
    sam2_status = probe_sam2_tiny(SAM2_TINY_CHECKPOINT, device=device)
    if not sam2_status.available:
        return {
            "mode": "real-sequence",
            "status": "blocked_missing_sam2",
            "sam2_tiny": {
                "available": False,
                "executed": False,
                "missing": list(sam2_status.missing),
                "reason": sam2_status.reason,
                "official_source": sam2_status.official_source,
            },
        }
    if not YOLO_MODEL.is_file():
        return {"mode": "real-sequence", "status": "blocked_missing_yolo", "model": str(YOLO_MODEL)}

    import torch
    import torchvision

    vram_before = _nvidia_memory_mib()
    detector = YoloDetector(YOLO_MODEL, meta=YOLO_META, device=device)
    vram_after_yolo = _nvidia_memory_mib()
    tracker = Sam2TinyTracker(SAM2_TINY_CHECKPOINT, device=device)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    vram_after_sam2 = _nvidia_memory_mib()

    pose_path = DEFAULT_OPEN_VIDEOS["pose_single"]
    crowd_path = DEFAULT_OPEN_VIDEOS["crowd_multi"]
    bus_path = DEFAULT_OPEN_SAMPLES[0]
    pose_frames = _read_video_frames(pose_path)
    crowd_frames = _read_video_frames(crowd_path)
    bus_image = cv2.imread(str(bus_path), cv2.IMREAD_COLOR)
    if not pose_frames or not crowd_frames or bus_image is None:
        return {"mode": "real-sequence", "status": "blocked_missing_open_samples"}

    # Warmup both real models on CUDA before timed sequences.
    detector._last_input = None
    warm_scan = detector.scan(1, pose_frames[0], include_masks=True, qr_fallback=False)
    warm_person = max([h for h in warm_scan.hits if h.label == "person"], key=lambda h: h.score)
    for _ in range(5):
        detector._last_input = None
        detector.scan(1, pose_frames[0], include_masks=True, qr_fallback=False)
        tracker.reset()
        tracker.select_target(1, pose_frames[0], TrackerPrompt(box=warm_person.bounds))
        tracker.track(2, pose_frames[1])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    # 1. Open-use real moving single-person video (60 frames)
    pose_report = _evaluate_real_video_track(
        name="open_video_pose_single",
        frames=pose_frames,
        detector=detector,
        tracker=tracker,
        person_rank=0,
        save_dir=save_dir,
    )

    # 2. Open-use real moving multi-person crowd video (62 frames, foreground target)
    crowd_fg_report = _evaluate_real_video_track(
        name="open_video_crowd_foreground",
        frames=crowd_frames,
        detector=detector,
        tracker=tracker,
        person_rank=0,
        save_dir=save_dir,
    )

    # 3. Open-use real crowd drift/unconfirmed target (rank 1) & immediate overlap target (rank 3)
    crowd_drift_report = _evaluate_real_video_track(
        name="open_video_crowd_drift_rank1",
        frames=crowd_frames,
        detector=detector,
        tracker=tracker,
        person_rank=1,
        save_dir=save_dir,
    )
    crowd_overlap_report = _evaluate_real_video_track(
        name="open_video_crowd_overlap_rank3",
        frames=crowd_frames,
        detector=detector,
        tracker=tracker,
        person_rank=3,
        save_dir=save_dir,
    )

    # 4. Derived prolonged occlusion + identity-swap pressure (auto-reset after max_unconfirmed_frames=5)
    occl_frames, occl_box = _build_derived_occlusion_and_swap_sequence(pose_frames, bus_image, detector)
    tracker.reset()
    occl_session = CameraPrivacySession(
        occl_frames[0].shape[1::-1],
        detector,
        tracker,
        CameraPrivacyConfig(style="blur", max_unconfirmed_frames=5),
    )
    occl_trace = []
    for idx, fr in enumerate(occl_frames, start=1):
        detector._last_input = None
        out = occl_session.select_target(idx, fr, TrackerPrompt(box=occl_box)) if idx == 1 else occl_session.process_frame(idx, fr)
        occl_trace.append({
            "frame_id": idx,
            "phase": "normal" if idx <= 12 else ("occluded" if idx <= 20 else "different_person_swap"),
            "state": str(out.state),
            "opaque": out.opaque,
            "reason": out.reason,
            "target_selected": occl_session.target_selected,
            "sam_score": round(out.metrics.tracker_score, 4),
        })
    occl_report = {
        "sequence": "derived_occlusion_and_identity_swap",
        "real_models": {"yolo": True, "sam2": True},
        "max_unconfirmed_frames": 5,
        "normal_protected": sum(1 for r in occl_trace if r["phase"] == "normal" and not r["opaque"]),
        "occluded_opaque": sum(1 for r in occl_trace if r["phase"] == "occluded" and r["opaque"]),
        "swap_blocked_opaque": sum(1 for r in occl_trace if r["phase"] == "different_person_swap" and r["opaque"]),
        "swap_leaked_protected": sum(1 for r in occl_trace if r["phase"] == "different_person_swap" and not r["opaque"]),
        "trace_samples": [r for r in occl_trace if r["frame_id"] in (1, 12, 13, 17, 18, 20, 21, 28)],
    }

    # 5. Derived real bystander approach -> overlap fail-closed + detector fail/missing fail-closed
    approach_frames, sel_box = _build_derived_bystander_approach_sequence(bus_image, detector)
    tracker.reset()
    approach_session = CameraPrivacySession(
        approach_frames[0].shape[1::-1],
        detector,
        tracker,
        CameraPrivacyConfig(style="blur", mask_dilation=4, priority_dilation=4, max_unconfirmed_frames=None),
    )
    approach_trace = []
    for idx, fr in enumerate(approach_frames, start=1):
        detector._last_input = None
        out = approach_session.select_target(idx, fr, TrackerPrompt(box=sel_box)) if idx == 1 else approach_session.process_frame(idx, fr)
        if save_dir is not None and idx in (1, len(approach_frames)):
            cv2.imwrite(str(save_dir / f"approach_f{idx:02d}_{out.state}_{out.reason}.png"), out.image)
        approach_trace.append({
            "frame_id": idx,
            "state": str(out.state),
            "opaque": out.opaque,
            "reason": out.reason,
            "bystanders": out.metrics.bystander_count,
            "sam_score": round(out.metrics.tracker_score, 4),
        })

    # Detector fault & missing-detection check while real SAM 2.1 Tiny is actively tracking
    tracker.reset()
    fault_wrapper = _FaultInjectingRealYoloWrapper(detector, error_frames={3}, empty_frames={4})
    fault_session = CameraPrivacySession(
        pose_frames[0].shape[1::-1],
        fault_wrapper,
        tracker,
        CameraPrivacyConfig(style="blur", max_unconfirmed_frames=5),
    )
    fault_trace = []
    for idx in range(1, 6):
        fr = pose_frames[idx - 1]
        out = fault_session.select_target(idx, fr, TrackerPrompt(box=warm_person.bounds)) if idx == 1 else fault_session.process_frame(idx, fr)
        fault_trace.append({
            "frame_id": idx,
            "injected": "yolo_error" if idx == 3 else ("yolo_empty" if idx == 4 else "none"),
            "state": str(out.state),
            "opaque": out.opaque,
            "reason": out.reason,
            "sam_score": round(out.metrics.tracker_score, 4),
        })

    torch_vram = (
        {
            "max_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
            "max_reserved_mib": round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1),
        }
        if torch.cuda.is_available()
        else None
    )
    vram_end = _nvidia_memory_mib()

    try:
        sam2_dist_ver = importlib.metadata.version("SAM-2")
    except Exception:
        sam2_dist_ver = "unknown"
    try:
        ort_ver = detector.session._sess_options is not None and importlib.metadata.version("onnxruntime-gpu")
    except Exception:
        ort_ver = "from_.venv-rapid"

    return {
        "mode": "real-sequence",
        "status": "ok",
        "real_yolo_executed": True,
        "real_sam2_executed": True,
        "verified_environment": {
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "torchvision": torchvision.__version__,
            "sam2_package": sam2_dist_ver,
            "sam2_official_repo": "https://github.com/facebookresearch/sam2",
            "sam2_pinned_commit": "2b90b9f5ceec907a1c18123530e92e794ad901a4",
            "sam2_checkpoint": str(SAM2_TINY_CHECKPOINT),
            "sam2_checkpoint_bytes": SAM2_TINY_CHECKPOINT.stat().st_size,
            "sam2_checkpoint_sha256": _sha256_file(SAM2_TINY_CHECKPOINT),
            "sam2_config": sam2_status.config_name,
            "yolo_model": str(YOLO_MODEL),
            "yolo_providers": detector.session.get_providers(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "gpu_capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
            "torch_arch_list": torch.cuda.get_arch_list() if torch.cuda.is_available() else [],
            "ort_info": ort_ver,
        },
        "vram": {
            "before_init": vram_before,
            "after_yolo_init": vram_after_yolo,
            "after_sam2_init": vram_after_sam2,
            "after_sequences": vram_end,
            "torch_cuda": torch_vram,
        },
        "sequences": {
            "open_video_pose_single": pose_report,
            "open_video_crowd_foreground": crowd_fg_report,
            "open_video_crowd_drift_rank1": crowd_drift_report,
            "open_video_crowd_overlap_rank3": crowd_overlap_report,
            "derived_occlusion_and_identity_swap": occl_report,
            "derived_bystander_approach": {
                "sequence": "derived_bystander_approach",
                "real_models": {"yolo": True, "sam2": True},
                "frames": len(approach_trace),
                "protected_disjoint_frames": sum(1 for r in approach_trace if not r["opaque"]),
                "overlap_opaque_frames": sum(1 for r in approach_trace if r["opaque"] and r["reason"] == "bystander_overlap"),
                "trace": approach_trace,
            },
            "real_sam2_with_detector_fault_injection": {
                "sequence": "real_sam2_with_detector_fault_injection",
                "real_models": {"yolo": True, "sam2": True},
                "trace": fault_trace,
            },
        },
    }


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("probe", "synthetic", "real-yolo", "real-sequence", "all"), default="all")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--require-real-sam2", action="store_true")
    parser.add_argument("--sample", type=Path, action="append", default=[])
    parser.add_argument("--save-dir", type=Path, default=None)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    payload: dict = {}
    if args.mode in ("probe", "all"):
        payload["probe"] = probe_backends(device=args.device)
    if args.mode in ("synthetic", "all"):
        payload["synthetic"] = run_synthetic_demo(save_dir=args.save_dir)
    if args.mode in ("real-yolo", "all"):
        samples = args.sample or [p for p in DEFAULT_OPEN_SAMPLES if p.is_file()]
        payload["real_yolo"] = run_real_yolo_demo(
            samples=samples,
            device=args.device,
            iterations=args.iterations,
            warmup=args.warmup,
            require_real_sam2=args.require_real_sam2,
            save_dir=args.save_dir,
        )
    if args.mode == "real-sequence":
        payload["real_sequence"] = run_real_sequence_demo(
            device=args.device,
            save_dir=args.save_dir,
        )

    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
