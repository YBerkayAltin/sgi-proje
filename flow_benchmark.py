"""Synthetic 1080p scroll-preview benchmark vs. hold-only baseline."""

from __future__ import annotations

from time import perf_counter

import cv2
import numpy as np

from ocr import Image, OcrText
from regional import scroll_preview

WIDTH = 1920
HEIGHT = 1080
TOTAL_FRAMES = 60
OCR_INTERVAL = 6
SCROLL_STEP_Y = 24
CAPTURE_FPS = 30.0
MASK_FILL = (0, 0, 0)


def build_synthetic_document(total_height: int) -> tuple[Image, list[tuple[str, tuple[int, int, int, int]]]]:
    """Render a 1080p-wide document with unique OCR text lines."""
    canvas = np.full((total_height, WIDTH, 3), 248, dtype=np.uint8)
    lines: list[tuple[str, tuple[int, int, int, int]]] = []
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.85
    thickness = 2
    row_height = 54
    for idx, y in enumerate(range(48, total_height - 40, row_height)):
        text = f"DOC-ROW-{idx:04d} | ACCOUNT-{(idx * 7919) % 100000:05d} | TOKEN-{(idx * 104729) % 1000000:06d}"
        x = 96 + (idx % 5) * 28
        (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
        cv2.putText(canvas, text, (x, y + th), font, scale, (25, 25, 25), thickness, cv2.LINE_AA)
        lines.append((text, (x, y, tw, th + baseline)))
    return canvas, lines


def viewport_frame(
    canvas: Image,
    lines: list[tuple[str, tuple[int, int, int, int]]],
    scroll_y: int,
) -> tuple[Image, Image, tuple[OcrText, ...]]:
    """Slice a 1080p viewport, its masked copy, and visible OcrText boxes."""
    raw = canvas[scroll_y : scroll_y + HEIGHT, 0:WIDTH].copy()
    masked = raw.copy()
    texts: list[OcrText] = []
    for idx, (label, (x, y, w, h)) in enumerate(lines):
        vy = y - scroll_y
        if vy < 0 or vy + h > HEIGHT:
            continue
        poly = ((x, vy), (x + w, vy), (x + w, vy + h), (x, vy + h))
        texts.append(OcrText(text=label, confidence=0.99, polygon=poly, bounds=(x, vy, w, h)))
        if idx % 3 == 0:
            cv2.rectangle(masked, (x, vy), (x + w, vy + h), MASK_FILL, -1)
    return raw, masked, tuple(texts)


def run_benchmark() -> None:
    doc_height = HEIGHT + TOTAL_FRAMES * SCROLL_STEP_Y + 120
    canvas, lines = build_synthetic_document(doc_height)

    frames = (viewport_frame(canvas, lines, i * SCROLL_STEP_Y) for i in range(TOTAL_FRAMES))

    hold_distinct = 0
    preview_distinct = 0
    preview_accepted = 0
    preview_attempts = 0
    hold_ms: list[float] = []
    preview_ms: list[float] = []

    for i, (raw, masked, texts) in enumerate(frames):
        if i % OCR_INTERVAL == 0:
            ref_before, ref_masked, ref_texts = raw, masked, texts
            hold_distinct += 1
            preview_distinct += 1
            continue

        t0 = perf_counter()
        _ = ref_masked
        hold_ms.append((perf_counter() - t0) * 1000.0)

        preview_attempts += 1
        t1 = perf_counter()
        composed = scroll_preview(ref_before, ref_masked, raw, ref_texts)
        preview_ms.append((perf_counter() - t1) * 1000.0)
        if composed is not None:
            preview_accepted += 1
            preview_distinct += 1

    hold_p50, hold_p95 = np.percentile(hold_ms, [50, 95])
    prev_p50, prev_p95 = np.percentile(preview_ms, [50, 95])
    hold_est_fps = (hold_distinct / TOTAL_FRAMES) * CAPTURE_FPS
    prev_est_fps = (preview_distinct / TOTAL_FRAMES) * CAPTURE_FPS

    print(f"Synthetic 1080p scroll benchmark ({TOTAL_FRAMES} frames, OCR ref every {OCR_INTERVAL} frames, {SCROLL_STEP_Y}px/frame)")
    print(f"hold_only      : p50={hold_p50:.3f} ms | p95={hold_p95:.3f} ms | distinct={hold_distinct}/{TOTAL_FRAMES} | est_fps={hold_est_fps:.1f} (not live)")
    print(f"scroll_preview : p50={prev_p50:.3f} ms | p95={prev_p95:.3f} ms | distinct={preview_distinct}/{TOTAL_FRAMES} (accepted={preview_accepted}/{preview_attempts}) | est_fps={prev_est_fps:.1f} (not live)")


if __name__ == "__main__":
    run_benchmark()

