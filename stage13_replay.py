"""Small paired evaluation of the three Stage 13 modes on synthetic data."""
from collections import Counter
from argparse import ArgumentParser
import json
from time import perf_counter

import numpy as np

from config import OcrConfig
from mask_eval import evaluate_safe_output, extract_stage_latency, summarize_evaluations
from ocr_worker import OcrWorker, RAPID_WARMUP_TIMEOUT
from robustness import Gold, Scene, motion, normalize, typography
from safe_frame import CaptureSource, SafeFrameManager
from sensitive import intersection_area
from sensitive_rules import Category, Status
from stage8_benchmark import new_scenes
from stage10b_ocr_compare import poll
from stage11_benchmark import canvas
from stage11_dataset import ROOT, SCREEN_ANNOTATIONS, screen_scenes


def form(theme):
    scene = Scene(f"form-{theme}", (900, 480), theme=theme)
    font = scene.font("segoeui.ttf", 23)
    scene.panel("Sentetik oturum", w=815, h=390)
    scene.ordinary("Passphrase", 95, 128, font)
    scene.draw.rectangle((94, 162, 435, 203), fill=scene.surface, outline=scene.ink, width=2)
    for x in range(117, 250, 14):
        scene.draw.ellipse((x, 179, x+6, 185), fill=scene.ink)
    scene.gold.append(Gold(Category.PASSWORD, "••••••••••", Status.SUSPECTED, ((117, 179, 132, 7),)))
    scene.ordinary("IBAN", 95, 244, font)
    scene.draw.rectangle((94, 278, 435, 318), fill=scene.surface, outline=scene.ink, width=2)
    scene.ordinary("Product code: REF-35719", 95, 350, font)
    return scene


def evaluate(worker, scenes, *, visual, fields, diagnose=False, scan_cache=None):
    for ident, (suite, scene) in enumerate(scenes, 1):
        size = scene.size
        bounds = (0, 0, *size)
        manager = SafeFrameManager(CaptureSource(suite, bounds, bounds), visual=visual, smart_fields=fields)
        image = scene.pixels()
        now = perf_counter()
        assert manager.queue(ident, now) and manager.begin(ident)
        cached = scan_cache is not None and ident in scan_cache
        if cached:
            scan = scan_cache[ident]
        else:
            assert worker.submit(ident, now, image)
            scan = poll(worker, ident, timeout=RAPID_WARMUP_TIMEOUT+5)
            if scan_cache is not None:
                scan_cache[ident] = scan
        if scan is None or scan.result.error or worker.fallback:
            raise RuntimeError(f"OCR işi tamamlanamadı ({scene.name}).")
        approved = manager.complete(scan)
        output = manager.output()
        complete_labels = suite == "synthetic"
        measured = evaluate_safe_output(
            output,
            size,
            scene.gold,
            frame_id=ident,
            approved=approved,
            complete_labels=complete_labels,
            annotated_boxes=getattr(scene, "annotated_boxes", ()),
            ordinary_pixels=np.asarray(scene.normal) if complete_labels else None,
        )
        published = measured["published"]
        shared_worker_overhead = scan_cache is not None and not cached and not visual and scan.visual is not None
        stage_ms = extract_stage_latency(
            output,
            published=published,
            ocr_ms=scan.result.elapsed_ms,
            visual_ms=scan.visual.elapsed_ms if scan.visual else None,
            cached_scan=cached,
            shared_worker_overhead=shared_worker_overhead,
        )
        row = {
            **measured,
            "suite": suite,
            "scene": scene.name,
            "size": size,
            "accepted": approved,
            "visual_error": scan.visual.error if scan.visual else None,
            "ocr_ms": scan.result.elapsed_ms,
            "visual_ms": scan.visual.elapsed_ms if scan.visual else None,
            "cached_scan": cached,
            "stage_ms": stage_ms,
            "gold": [],
        }
        if published:
            metrics = output.metrics
            row.update(
                field_ms=metrics.field_ms,
                total_ms=stage_ms["e2e_ms"],
                model_labels=dict(Counter(hit.label for hit in scan.visual.hits)) if scan.visual else {},
            )
            for item, geom in zip(scene.gold, measured["gold"], strict=True):
                entry = {
                    **geom,
                    "visual_labels": sorted({hit.label for hit in (scan.visual.hits if scan.visual else ())
                                             if any(intersection_area(hit.bounds, b) for b in item.boxes)}),
                    "ocr_read": normalize(item.text) in normalize(" ".join(t.text for t in scan.result.texts
                                  if any(intersection_area(t.bounds, b) for b in item.boxes))),
                }
                if diagnose and item.category == Category.API_KEY:
                    boxes = [(0, y-3, size[0], h+6) for _, y, _, h in item.boxes]
                    entry["synthetic_ocr_context"] = [
                        {"text": t.text, "box": t.bounds} for t in scan.result.texts
                        if any(intersection_area(t.bounds, box) for box in boxes)]
                row["gold"].append(entry)
        yield row


def run(device, scenes, *, visual=False, fields=False, diagnose=False):
    worker = OcrWorker(OcrConfig(device=device, visual=visual))
    try:
        worker.prepare()
        poll(worker, 0, timeout=RAPID_WARMUP_TIMEOUT+5)
        if worker.device != "gpu" or worker.fallback:
            raise RuntimeError(f"{device} GPU başlatılamadı.")
        rows = list(evaluate(worker, scenes, visual=visual, fields=fields, diagnose=diagnose))
        return {
            "device": worker.gpu_name,
            "warm_ms": worker.warm_elapsed_ms,
            "summary": summarize_evaluations(rows),
            "rows": rows,
        }
    finally:
        worker.close()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--diagnose-api", action="store_true")
    parser.add_argument("--focused", action="store_true", help="Karşılaştırmalı kutu kontrolünde aynı işçi yanıtlarını kullan.")
    parser.add_argument("--screenleak", action="store_true", help="Yereldeki ScreenLeak örnekleminin tamamını ölç.")
    parser.add_argument("--validation", action="store_true", help="Ayrı sentetik yazı tipi grubunu ölç.")
    args = parser.parse_args()
    if args.screenleak or args.validation:
        if args.screenleak and args.validation:
            parser.error("--screenleak ve --validation ayrı çalıştırılmalıdır.")
        if args.screenleak:
            if not (ROOT / SCREEN_ANNOTATIONS).is_file():
                parser.error("Yerel ScreenLeak örneklemi bulunamadı.")
            scenes = [("screenleak", scene) for scene in screen_scenes(ROOT)]
        else:
            scenes = [("synthetic", scene) for scene in typography("eval")]
        result = {"ocr": run("gpu", scenes), "hybrid": run("gpu", scenes, visual=True)}
        print(json.dumps(result, indent=2))
        return
    stage11 = (("synthetic", canvas(next(new_scenes("eval")), (1280,720))),
               ("synthetic", canvas(next(s for s in motion("eval") if s.name == "eval-open"), (1920,1080))))
    if args.diagnose_api:
        print(json.dumps(run("rapid", stage11, diagnose=True), indent=2))
        return
    if args.focused:
        scenes = [("synthetic", form("light")), ("synthetic", form("dark"))]
        failed = {"det_0065_slack", "det_01090_cursor", "det_01979_outlook", "det_01239_terminal", "det_00075_slack"}
        if (ROOT / SCREEN_ANNOTATIONS).is_file():
            scenes += [("screenleak", scene) for scene in screen_scenes(ROOT) if scene.name in failed]
        worker = OcrWorker(OcrConfig(device="gpu", visual=True))
        cache = {}
        try:
            worker.prepare()
            poll(worker, 0, timeout=RAPID_WARMUP_TIMEOUT+5)
            if worker.device != "gpu" or worker.fallback:
                raise RuntimeError("PaddleOCR GPU başlatılamadı.")
            result = {name: list(evaluate(worker, scenes, visual=visual, fields=fields, scan_cache=cache))
                      for name, visual, fields in (("ocr", False, False), ("hybrid", True, False),
                                                   ("hybrid_fields", True, True))}
            result["summary"] = {name: summarize_evaluations(result[name])
                                 for name in ("ocr", "hybrid", "hybrid_fields")}
            print(json.dumps(result, indent=2))
        finally:
            worker.close()
        return
    scenes = [*stage11, ("synthetic", form("light")), ("synthetic", form("dark"))]
    corpus = ROOT / SCREEN_ANNOTATIONS
    if corpus.is_file():
        external = list(screen_scenes(ROOT))
        scenes.extend(("screenleak", s) for s in ([s for s in external if s.gold][:5]
                                                + [s for s in external if not s.gold][:1]))
    print(json.dumps({"ocr": run("gpu", scenes), "hybrid": run("gpu", scenes, visual=True),
                      "hybrid_fields": run("gpu", scenes, visual=True, fields=True),
                      "rapid_regressions": run("rapid", stage11)}, indent=2))


if __name__ == "__main__":
    main()
