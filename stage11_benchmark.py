"""Short same-pixel OCR comparison using the production worker and approval path."""
from argparse import ArgumentParser
from dataclasses import replace
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
from time import perf_counter
import unicodedata

import numpy as np
from PIL import Image

from config import OcrConfig
from masking import mask_frame
from ocr_worker import RAPID_WARMUP_TIMEOUT, OcrWorker
from regional import RegionalConfig
from robustness import Scene, measure, motion, typography
from safe_frame import CaptureSource, SafeFrameManager
from sensitive import SensitiveResult
from sensitive_eval import Scores
from sensitive_rules import Category, Status, find_matches
from stage8_benchmark import new_scenes
from stage10b_live import source_scene
from stage10b_ocr_compare import poll
from stage10b_summary import distribution
from stage11_dataset import ROOT, TEXT_LABELS, read_rows, screen_scenes


def canvas(original, size):
    scene = Scene(original.name, size, theme=original.theme)
    scene.image.paste(original.image, (25, 94))
    scene.normal.paste(original.normal, (25, 94))
    scene.gold = [replace(gold, boxes=tuple((x + 25, y + 94, w, h) for x, y, w, h in gold.boxes))
                  for gold in original.gold]
    return scene


def synthetic_cases():
    survey = {item.name: item for item in motion("dev")}
    dark = {item.name: item for item in motion("eval")}
    font = next(item for item in typography("eval") if item.name == "eval-font-12")
    rich = next(new_scenes("eval"))
    for token in (11, 15, 23, 27):
        scene, _ = source_scene(survey["dev-scroll-y"], token, offset=(25, 100 + ((token - 10) % 12) * 12))
        scene.name = f"iban-{token}"
        yield "synthetic", False, (scene,)
    for size in ((1280, 720), (1920, 1080)):
        for scene in (rich, font, dark["eval-open"]):
            yield "synthetic", False, (canvas(scene, size),)
        yield "synthetic", True, tuple(canvas(survey[f"dev-{name}"], size) for name in ("initial", "suffix"))


def measure_sequence(worker, source, regional, scenes, *, tracking=False, visual=False, fields=False):
    size = scenes[0].size
    bounds = (0, 0, *size)
    manager = SafeFrameManager(CaptureSource(source, bounds, bounds),
                               regional=RegionalConfig(enabled=regional, motion=tracking),
                               visual=visual, smart_fields=fields)
    ident = 0
    for scene in scenes:
        image = scene.pixels()
        attempts = []
        for _ in range(2):
            plan = manager.plan(image)
            if plan.regions == ():
                raise ValueError("Karşılaştırmada yeni OCR gerektiren bir kare bekleniyordu.")
            ident += 1
            started = perf_counter()
            assert manager.queue(ident, started, plan=plan) and manager.begin(ident)
            assert worker.submit(ident, started, image, plan.regions, prepared=plan.regions is not None)
            scan = poll(worker, ident)
            if scan is None or scan.result.error or worker.fallback:
                raise RuntimeError(f"OCR çalıştırılamadı: {scene.name}")
            accepted = manager.complete(scan)
            attempts.append({"mode": "regional" if scan.regional else "full", "reason": plan.reason,
                             "ocr_ms": scan.result.elapsed_ms, "prediction_ms": scan.result.prediction_ms,
                             "pixels": sum(w * h for w, h in scan.result.input_sizes), "accepted": accepted,
                             "failure": manager.output().failure})
            if accepted:
                break
        row = {"suite": source, "scene": scene.name, "size": size, "attempts": attempts,
               "approved": accepted, "gold_count": len(scene.gold), "result": None}
        if accepted:
            approved = manager.approved
            # Apply the approved geometry to a white proxy so naturally black pixels
            # in external screenshots do not count as opaque mask coverage.
            result = SensitiveResult(ident, approved.protected, 0.0)
            white = mask_frame(np.full_like(image, 255), result, size, manager.policy, owned=True).image
            # A visual region can contribute to pixel coverage without identifying a
            # credential type. Only map model labels with a direct category match.
            visual_categories = {"visual:private_email": Category.EMAIL, "visual:private_phone": Category.PHONE}
            scored = tuple(replace(hit, category=visual_categories.get(hit.category, hit.category))
                           for hit in approved.protected if hit.category in Category._value2member_map_
                           or hit.category in visual_categories)
            measured = measure(scene, replace(manager.output(), image=white), scored, scan.result.texts, source)
            if source != "synthetic":
                for key in ("extra_fraction", "normal_covered", "normal_total", "status_matches"):
                    del measured[key]
                for category in measured["categories"].values():
                    category["fp"] = None
            row["result"] = measured
        yield row


def normalize_document(text):
    text = re.sub(r"<[^>]*>", " ", text)
    text = re.sub(r"(?m)^\s*#+\s*", "", text)
    return " ".join(unicodedata.normalize("NFC", text).split())


def document_rows(worker, root, manifest):
    folder = root / "turkish-ocr"
    for index, entry in enumerate(manifest["documents"], 1):
        with Image.open(folder / entry["image"]) as file:
            image = np.asarray(file.convert("RGB"))[:, :, ::-1].copy()
        assert worker.submit(index, perf_counter(), image)
        scan = poll(worker, index)
        if scan is None or scan.result.error or worker.fallback:
            raise RuntimeError(f"Belge OCR çalıştırılamadı: {entry['id']}")
        expected = normalize_document((folder / entry["reference"]).read_text(encoding="utf-8-sig"))
        predicted = normalize_document(" ".join(block.text for block in scan.result.texts))
        yield {"id": entry["id"], "ocr_ms": scan.result.elapsed_ms, "reference_chars": len(expected),
               "recognized_chars": len(predicted), "text_similarity": SequenceMatcher(None, expected, predicted,
                                                                                       autojunk=False).ratio()}


def text_scores(root):
    scores = {category: Scores() for category in Category}
    unscored = []
    negative = 0
    rows = read_rows(root / "turkish-pii/pii_corpus.jsonl")
    for ident, row in enumerate(rows, 1):
        text = row["text"]
        spans = [span for span in row["entities"] if span["type"] in TEXT_LABELS]
        if any(text[span["start"]:span["end"]] != span["value"] for span in spans):
            unscored.append(ident)
            continue
        negative += not row["entities"]
        expected = {(TEXT_LABELS[span["type"]], span["start"], span["end"]) for span in spans}
        actual = {(hit.category, hit.start, hit.end) for hit in find_matches(text, {len(text)})
                  if hit.status != Status.INVALID and hit.category in TEXT_LABELS.values()}
        for category, _, _ in expected & actual:
            scores[category].tp += 1
        for category, _, _ in expected - actual:
            scores[category].fn += 1
        for category, _, _ in actual - expected:
            scores[category].fp += 1
    return {"rows": len(rows), "negative": negative, "inconsistent_offsets_excluded": unscored,
            "counts": {category: {**vars(score), "f1": score.f1} for category, score in scores.items()}}


def run(device, external):
    worker = OcrWorker(OcrConfig(device=device))
    try:
        worker.prepare()
        poll(worker, 0, timeout=RAPID_WARMUP_TIMEOUT + 5 if device == "rapid" else 95)
        if worker.device != "gpu" or worker.fallback:
            raise RuntimeError(f"{device} GPU hazırlanamadı.")
        warm = worker.warm_result
        rows = [row for source, regional, scenes in synthetic_cases()
                for row in measure_sequence(worker, source, regional, scenes)]
        timing = {f"{width}x{height}": {
            mode: distribution(attempt["ocr_ms"] for row in rows if row["size"] == (width, height)
                               for attempt in row["attempts"] if attempt["mode"] == mode)
            for mode in ("full", "regional")} for width, height in ((1280, 720), (1920, 1080))}
        documents = []
        if external:
            for scene in screen_scenes(external):
                rows.extend(measure_sequence(worker, "screenleak", False, (scene,)))
            manifest = json.loads((external / "manifest.json").read_text(encoding="utf-8"))
            documents.extend(document_rows(worker, external, manifest))
        return {"device": worker.gpu_name, "warmup_ms": worker.warm_elapsed_ms,
                "model_load_ms": warm.model_load_ms, "first_prediction_ms": warm.first_prediction_ms,
                "timing_ms": timing, "scenes": rows, "documents": documents}
    finally:
        worker.close()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("gpu", "rapid"), required=True)
    parser.add_argument("--external", type=Path, nargs="?", const=ROOT)
    args = parser.parse_args()
    result = run(args.device, args.external)
    if args.external:
        result["text_rules"] = text_scores(args.external)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
