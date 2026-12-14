"""Reproduce Stage 6 measurements with synthetic frames, without capturing the desktop."""
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
from statistics import fmean
from time import perf_counter, sleep

import cv2
import numpy as np
import psutil
from PIL import Image, ImageDraw, ImageFont

import safe_frame
from config import OcrConfig
from masking import MaskPolicy
from ocr_worker import OcrWorker
from regional import RegionalConfig, pixel_changes
from safe_frame import CaptureSource, SafeFrameManager
from sensitive import intersection_area
from sensitive_eval import Scores
from sensitive_rules import Category, Status

SIZE = (820, 420)
SOURCE = CaptureSource("synthetic", (0, 0, *SIZE), (0, 0, *SIZE))


def scene(version=0, large=False):
    canvas = Image.new("RGB", SIZE, (225, 238, 247) if large else (250, 247, 241))
    draw = ImageDraw.Draw(canvas)
    x = 320 if large else 45
    dark = (35, 47, 69)
    draw.rectangle((x - 10, 258, x + 345, 313), fill=dark)
    fontdir = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    rows = [(Category.PASSWORD, "Parola: ", "DemoPassStage6-A1!" if version == 0 else "DemoPassStage6-B2!",
             31, 38, (18, 20, 32)),
            (Category.CARD, "Card: ", "4242 4242 4242 4242", 28, 152, (18, 20, 32)),
            (Category.EMAIL, "Email: ", "demo@example.invalid", 21, 267,
             (119, 135, 150) if large else (250, 250, 250))]
    truth = []
    for category, label, value, size, y, color in rows:
        font = ImageFont.truetype(str(fontdir / "segoeui.ttf"), size)
        draw.text((x, y), label + value, font=font, fill=color)
        l, t, r, b = draw.textbbox((int(x + draw.textlength(label, font=font)), y), value, font=font)
        truth.append((category, (l, t, r - l, b - t)))
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR), truth


class Resources:
    def __init__(self):
        self.process = psutil.Process()
        self.start = perf_counter()
        self.peak = 0
        self.cpu_start = self.sample()

    def sample(self):
        cpu = rss = 0
        for process in (self.process, *self.process.children(recursive=True)):
            try:
                times = process.cpu_times()
                cpu += times.user + times.system
                rss += process.memory_info().rss
            except psutil.NoSuchProcess:
                pass
        self.peak = max(self.peak, rss)
        return cpu

    def result(self):
        cpu = self.sample() - self.cpu_start
        return {"cpu_s": round(cpu, 3), "cpu_pct_one_core": round(100 * cpu / (perf_counter() - self.start), 1),
                "peak_rss_mib": round(self.peak / (1024 * 1024), 1)}


def receive(worker, frame_id, resources=None):
    end = perf_counter() + 90
    while perf_counter() < end:
        scan = worker.poll(frame_id, perf_counter())
        if scan is not None:
            return scan
        if resources is not None:
            resources.sample()
        sleep(0.01)
    raise RuntimeError("OCR zaman aşımı")


def scores_for(output, findings, truth):
    remaining = list(truth)
    scores = Scores()
    for hit in findings:
        if hit.status == Status.INVALID:
            continue
        index = next((i for i, (category, box) in enumerate(remaining)
                      if hit.category == category and intersection_area(hit.source_bounds, box) >= 0.8 * box[2] * box[3]), None)
        if index is None:
            scores.fp += 1
        else:
            scores.tp += 1
            remaining.pop(index)
    scores.fn += len(remaining)
    uncovered = sum(bool(np.any(output.image[y:y + h, x:x + w])) for _, (x, y, w, h) in truth)
    return scores, uncovered


def run_case(worker, name, frames, regional, *, scale=1.0, interval=0):
    manager = SafeFrameManager(SOURCE, MaskPolicy(), ocr_scale=scale, regional=regional)
    snapshots = []
    approved_findings = ()
    original = safe_frame.analyze_sensitive

    def observe(*args, **kwargs):
        result = original(*args, **kwargs)
        snapshots[:] = result.findings
        return result

    metrics, invocations = [], []
    scores = Scores()
    skipped = uncovered = 0
    resource = Resources()
    started = perf_counter()
    safe_frame.analyze_sensitive = observe
    try:
        frame_id = 0
        for index, (image, truth) in enumerate(frames):
            while perf_counter() < started + index * interval:
                resource.sample()
                sleep(0.01)
            arrived = perf_counter()
            for _ in range(2):
                plan = manager.plan(image)
                if plan.regions == ():
                    skipped += 1
                    break
                frame_id += 1
                if not manager.queue(frame_id, arrived, plan=plan, captured_done_at=arrived) or not manager.begin(frame_id):
                    raise RuntimeError("Deney karesi sıraya alınamadı.")
                worker.submit(frame_id, perf_counter(), image, plan.regions, prepared=plan.regions is not None)
                scan = receive(worker, frame_id, resource)
                invocations.append({"mode": "regional" if scan.regional else "full", "reason": plan.reason,
                                    "ocr_ms": round(scan.result.elapsed_ms, 2), "crops": len(scan.result.input_sizes)})
                if manager.complete(scan):
                    approved_findings = tuple(snapshots)
                    stats = manager.output().metrics
                    metrics.append({"mode": stats.mode, "ocr_ms": round(stats.ocr_ms, 2),
                                    "approval_ms": round(stats.total_ms, 2), "update_ms": stats.update_ms})
                    break
            if manager.output().frame_id is None:
                raise RuntimeError("Deneyde onaylı kare üretilemedi.")
            current, missed = scores_for(manager.output(), approved_findings, truth)
            scores.tp += current.tp
            scores.fp += current.fp
            scores.fn += current.fn
            uncovered += missed
        while perf_counter() < started + len(frames) * interval:
            resource.sample()
            sleep(0.01)
    finally:
        safe_frame.analyze_sensitive = original

    updates = [item["update_ms"] for item in metrics if item["update_ms"] is not None]
    data = {"case": name, "jobs": len(invocations), "model_calls": sum(item["crops"] for item in invocations),
            "skips": skipped, "approvals": len(metrics), "updates_hz": round(1000 / fmean(updates), 3) if updates else 0,
            "jobs_detail": invocations, "approvals_detail": metrics, "uncovered_truth": uncovered,
            **asdict(scores), "precision": scores.precision, "recall": scores.recall, "f1": scores.f1,
            **resource.result()}
    print(json.dumps(data, ensure_ascii=True), flush=True)


def warm(worker, image):
    worker.submit(-1, perf_counter(), image)
    if receive(worker, -1).result.error:
        raise RuntimeError("Sentetik ısınma OCR'ı başarısız.")


def change_probe(image):
    modified = image.copy()
    modified[10:30, 550:600, 0] -= 1
    modified[40:57, 555:610] = 30
    modified[66:82, 550:590] -= 8
    modified[90:107, 551:552] -= 60
    exact = pixel_changes(image, modified) != 0
    start = perf_counter()
    a, b = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in (image, modified)]
    gray_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    diff = cv2.absdiff(a, b)
    diff_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    _, thresh = cv2.threshold(diff, 20, 255, cv2.THRESH_BINARY)
    threshold_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    morph = cv2.morphologyEx(cv2.dilate(thresh, np.ones((5, 5), np.uint8)), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    morph_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    small = [cv2.resize(j, (410, 210), interpolation=cv2.INTER_AREA) for j in (a, b)]
    _, scale = cv2.threshold(cv2.absdiff(*small), 20, 255, cv2.THRESH_BINARY)
    scale = cv2.resize(scale, SIZE, interpolation=cv2.INTER_NEAREST)
    scale_ms = (perf_counter() - start) * 1000
    print(json.dumps({"probe": "change", "changed_pixels": int(exact.sum()),
                      "stages": {name: {"ms": round(ms, 3), "pixel_recall": round(float(np.count_nonzero(output[exact])) / exact.sum(), 3),
                                        "pixels": int(np.count_nonzero(output))}
                                 for name, output, ms in (("gray_and_diff", diff, gray_ms + diff_ms),
                                                          ("threshold20", thresh, threshold_ms), ("dilate_close", morph, morph_ms),
                                                          ("scale_half_threshold20", scale, scale_ms))}}), flush=True)


def main():
    first, changed, large = scene(), scene(1), scene(1, large=True)
    change_probe(first[0])
    policy = RegionalConfig(full_interval=30)
    full = replace(policy, enabled=False)
    worker = OcrWorker(OcrConfig())
    try:
        warm(worker, first[0])
        for name, frames, interval in (("A", [first] * 4, 2.0), ("B", [first, changed], 0),
                                       ("C", [first, large], 0)):
            run_case(worker, name + "_full", frames, full, interval=interval)
            run_case(worker, name + "_regional", frames, policy, interval=interval)
        run_case(worker, "periodic", [first] * 3, replace(policy, full_interval=1.5), interval=2.3)
        run_case(worker, "preprocess_original", [first, large], full)
    finally:
        worker.close()

    for name, mode, scale in (("gray", "gray", 1.0), ("scaled", "original", 1.5), ("otsu", "otsu", 1.0)):
        worker = OcrWorker(OcrConfig(preprocessing=mode, scale=scale))
        try:
            warm(worker, first[0])
            run_case(worker, "preprocess_" + name, [first, large], full, scale=scale)
        finally:
            worker.close()


if __name__ == "__main__":
    main()
