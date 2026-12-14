"""Short paired PaddleOCR replay for a 1920x1080 synthetic scroll."""
from dataclasses import replace
import json
from time import perf_counter

from config import OcrConfig
from mask_eval import evaluate_gold_transition, extract_stage_latency, summarize_evaluations
from ocr_worker import OcrWorker
from regional import RegionalConfig, translate
from robustness import Scene, motion
from safe_frame import CaptureSource, SafeFrameManager
from stage10b_ocr_compare import poll


SIZE = (1920, 1080)
OFFSETS = ((55, 96), (55, 120), (55, 144), (55, 168), (55, 144), (55, 120), (55, 96))


def shifted_gold(gold, offset):
    return tuple(replace(item, boxes=tuple(translate(box, offset) for box in item.boxes)) for item in gold)


def run(worker, tracking):
    bounds = (0, 0, *SIZE)
    manager = SafeFrameManager(CaptureSource("synthetic", bounds, bounds), regional=RegionalConfig(motion=tracking))
    original = next(scene for scene in motion("dev") if scene.name == "dev-scroll-y")
    ident = 0
    previous_offset = None
    previous_gold = ()
    for index, offset in enumerate(OFFSETS, 1):
        scene = Scene("1080p-scroll", SIZE)
        scene.image.paste(original.image, offset)
        image = scene.pixels()
        current_gold = shifted_gold(original.gold, offset)
        for attempt in (1, 2):
            plan = manager.plan(image)
            ident += 1
            scan = None
            approved = False
            if plan.regions != ():
                now = perf_counter()
                assert manager.queue(ident, now, plan=plan) and manager.begin(ident)
                assert worker.submit(ident, now, image, plan.regions, prepared=plan.regions is not None)
                scan = poll(worker, ident)
                if scan is None or scan.result.error or worker.fallback:
                    raise RuntimeError("PaddleOCR GPU taraması tamamlanamadı.")
                approved = manager.complete(scan)
            published = manager.output()
            measured = evaluate_gold_transition(
                published,
                SIZE,
                current_gold,
                previous_gold,
                frame_id=ident,
                approved=approved,
                complete_labels=True,
            )
            ocr_ms = scan.result.elapsed_ms if scan else None
            stage_ms = extract_stage_latency(
                published,
                published=measured["published"],
                ocr_ms=ocr_ms,
                motion_ms=plan.motion_ms,
            )
            missing = ([item["category"] for item in measured["gold"] if item["coverage_status"] != "full"]
                       if measured["published"] else None)
            metrics = published.metrics if measured["published"] else None
            motion_evidence = {
                "mode": plan.reason,
                "shift": plan.shift,
                "reused_pixels": metrics.reused_pixels if metrics is not None else 0,
                "motion_reused": bool(measured["published"] and plan.shift is not None and plan.reason == "motion"),
                "origin_alone_proves_motion": False,
            }
            yield {
                **measured,
                "sequence_frame": index,
                "attempt": attempt,
                "offset": offset,
                "previous_offset": previous_offset,
                "mode": plan.reason,
                "shift": plan.shift,
                "motion_ms": plan.motion_ms,
                "ocr_pixels": sum(w*h for w, h in scan.result.input_sizes) if scan else 0,
                "ocr_ms": ocr_ms,
                "approved": approved,
                "missing": missing,
                "failure": published.failure if scan else None,
                "stage_ms": stage_ms,
                "motion_evidence": motion_evidence,
            }
            if measured["published"]:
                previous_offset = offset
                previous_gold = current_gold
            if approved or scan is None:
                break


def summarize_scroll(rows):
    final_by_frame = {row["sequence_frame"]: row for row in rows}
    return {**summarize_evaluations(list(final_by_frame.values())), "attempts": len(rows)}


def main():
    worker = OcrWorker(OcrConfig(device="gpu"))
    try:
        worker.prepare()
        poll(worker, 0)
        if worker.device != "gpu" or worker.fallback:
            raise RuntimeError("PaddleOCR GPU hazır değil.")
        off_rows = list(run(worker, False))
        on_rows = list(run(worker, True))
        print(json.dumps({
            "size": SIZE,
            "device": worker.gpu_name,
            "off": off_rows,
            "on": on_rows,
            "summary": {
                "off": summarize_scroll(off_rows),
                "on": summarize_scroll(on_rows),
            },
        }, indent=2))
    finally:
        worker.close()


if __name__ == "__main__":
    main()
