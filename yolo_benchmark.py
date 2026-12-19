"""Headless Phase 0 ONNX CUDA benchmark for YOLO/YOLOE models on RTX 5060."""
from __future__ import annotations

from argparse import ArgumentParser
import json
import os
from pathlib import Path
from statistics import fmean, median, quantiles
import subprocess
import tempfile
from time import perf_counter

import cv2
import numpy as np

from visual_yolo import YOLO_MODEL_DIR, YoloDetector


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
    first = out.splitlines()[0]
    parts = [part.strip() for part in first.split(",")]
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
        "fps_p95": round(1000.0 / p95, 2) if p95 > 0 else 0.0,
    }


def _synthetic_scene(width: int, height: int, index: int) -> np.ndarray:
    img = np.full((height, width, 3), 232, dtype=np.uint8)
    x = 80 + (index * 7) % max(40, width - 380)
    y = 60 + (index * 5) % max(40, height - 280)
    cv2.rectangle(img, (x, y), (x + 260, y + 180), (42, 68, 120), -1)
    cv2.rectangle(img, (x + 20, y + 20), (x + 220, y + 120), (220, 224, 232), -1)
    cv2.putText(img, f"Frame {index}", (x + 32, y + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 30, 40), 2)
    return img


def benchmark_model(
    model_path: Path,
    meta_path: Path | None,
    *,
    width: int,
    height: int,
    include_masks: bool,
    warmup: int = 10,
    iterations: int = 100,
) -> dict:
    mem_before = _nvidia_memory_mib()
    detector = YoloDetector(model_path, meta=meta_path, device="cuda")
    if meta_path is None:
        detector.classes = tuple(f"coco_{i}" for i in range(80))
    providers = detector.session.get_providers()
    input_shapes = [i.shape for i in detector.session.get_inputs()]
    output_shapes = [o.shape for o in detector.session.get_outputs()]

    # Prebuild distinct frames so YoloDetector._last_input cache is never hit during timing.
    frames = [_synthetic_scene(width, height, i) for i in range(warmup + iterations)]
    for idx in range(warmup):
        res = detector.scan(idx + 1, frames[idx], include_masks=include_masks, qr_fallback=False)
        assert res.error is None and not res.reused

    timings_ms: list[float] = []
    hits_counts: list[int] = []
    mem_peak = _nvidia_memory_mib()
    for idx in range(iterations):
        frame = frames[warmup + idx]
        t0 = perf_counter()
        res = detector.scan(warmup + idx + 1, frame, include_masks=include_masks, qr_fallback=False)
        t1 = perf_counter()
        assert res.error is None and not res.reused
        timings_ms.append((t1 - t0) * 1000.0)
        hits_counts.append(len(res.hits))
        if idx % 25 == 0:
            snap = _nvidia_memory_mib()
            if snap and (mem_peak is None or snap["used_mib"] > mem_peak["used_mib"]):
                mem_peak = snap

    return {
        "model": model_path.name,
        "resolution": [width, height],
        "include_masks": include_masks,
        "providers": providers,
        "input_shapes": input_shapes,
        "output_shapes": output_shapes,
        "timing": _distribution(timings_ms),
        "avg_hits": round(fmean(hits_counts), 3),
        "vram_before": mem_before,
        "vram_peak": mem_peak,
    }


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    default_out = Path(tempfile.gettempdir()) / "sgi_phase0_yolo_bench.json"
    parser.add_argument("--json", type=Path, default=default_out)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()

    yoloe_path = YOLO_MODEL_DIR / "yoloe_privacy_seg.onnx"
    yoloe_meta = YOLO_MODEL_DIR / "yoloe_privacy_seg.json"
    yolo11_path = YOLO_MODEL_DIR / "yolo11n_seg.onnx"

    cases = [
        ("yoloe_privacy_1080p_det", yoloe_path, yoloe_meta, 1920, 1080, False),
        ("yoloe_privacy_720p_seg", yoloe_path, yoloe_meta, 1280, 720, True),
        ("yoloe_privacy_1080p_seg", yoloe_path, yoloe_meta, 1920, 1080, True),
        ("yolo11n_1080p_det", yolo11_path, None, 1920, 1080, False),
        ("yolo11n_720p_seg", yolo11_path, None, 1280, 720, True),
    ]

    results = {}
    for label, model_path, meta_path, width, height, masks in cases:
        if not model_path.is_file():
            results[label] = {"skipped": f"missing {model_path}"}
            continue
        results[label] = benchmark_model(
            model_path,
            meta_path,
            width=width,
            height=height,
            include_masks=masks,
            warmup=args.warmup,
            iterations=args.iterations,
        )

    payload = {"gpu": _nvidia_memory_mib(), "benchmarks": results}
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"JSON: {args.json}")
    for label, entry in results.items():
        if "timing" not in entry:
            print(f"{label:26s}: {entry}")
            continue
        t = entry["timing"]
        vram = entry["vram_peak"]["used_mib"] if entry.get("vram_peak") else "?"
        print(
            f"{label:26s}: p50={t['p50_ms']:5.2f}ms p95={t['p95_ms']:5.2f}ms "
            f"max={t['max_ms']:5.2f}ms fps_mean={t['fps_mean']:6.1f} vram={vram} MiB "
            f"out={entry['output_shapes']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
