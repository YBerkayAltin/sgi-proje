"""Compare final masking modes on the same local, annotated scenes."""
import json
from collections import Counter, defaultdict
from dataclasses import replace

from config import OcrConfig
from ocr_worker import OcrWorker, RAPID_WARMUP_TIMEOUT
from robustness import motion, typography
from sensitive_rules import Category
from stage8_benchmark import new_scenes
from stage10b_ocr_compare import poll
from stage11_benchmark import canvas, measure_sequence
from stage11_dataset import ROOT, screen_scenes
from stage13_replay import form


def ratio(num, den):
    return num / den if den else None


def evaluate(rows, synthetic):
    totals = Counter()
    categories = defaultdict(Counter)
    for row in rows:
        totals["frames"] += 1
        result = row["result"]
        if result is None:
            totals["rejected"] += 1
            totals["gold_in_rejected"] += row["gold_count"]
            continue
        for key in ("gold", "covered", "partial", "uncovered", "normal_covered", "normal_total"):
            totals[key] += result.get(key, 0)
        for key, value in result["categories"].items():
            if key in Category._value2member_map_:
                for score, n in value.items():
                    if n is not None:
                        categories[key][score] += n

    def scores(counts):
        tp, fp, fn = (counts[field] for field in ("tp", "fp", "fn"))
        return {"true_positive": tp, "false_positive": fp if synthetic else None, "false_negative": fn,
                "precision": ratio(tp, tp + fp) if synthetic else None,
                "recall": ratio(tp, tp + fn),
                "f1": ratio(2*tp, 2*tp + fp + fn) if synthetic else None}

    return {"counts": dict(totals), "category_scores": {key: scores(value) for key, value in categories.items()},
            "detection": scores(sum(categories.values(), Counter())),
            "mask_full": ratio(totals["covered"], totals["gold"]),
            "mask_partial": ratio(totals["partial"], totals["gold"]),
            "mask_missing": ratio(totals["uncovered"], totals["gold"]),
            "normal_ink_masked": ratio(totals["normal_covered"], totals["normal_total"]) if synthetic else None}


def main():
    size = 1280, 720
    dev = {scene.name: scene for scene in motion("dev")}
    synthetic = [
        tuple(canvas(dev[f"dev-{key}"], size) for key in ("initial", "type", "clear", "scroll-y", "move", "open")),
        tuple(canvas(scene, size) for scene in (*tuple(typography("eval"))[:3], form("light"), form("dark"))),
        tuple(canvas(scene, size) for scene in tuple(new_scenes("eval"))[:3]),
    ]
    wanted = {"det_0065_slack", "det_01090_cursor", "det_01979_outlook", "det_01239_terminal", "det_00075_slack"}
    external = [scene for scene in screen_scenes(ROOT) if scene.name in wanted]
    assert len(external) == len(wanted), "Yerel ScreenLeak karşılaştırma örneklemi eksik."
    worker = OcrWorker(OcrConfig(device="gpu", visual=True))
    try:
        worker.prepare()
        poll(worker, 0, timeout=RAPID_WARMUP_TIMEOUT)
        assert worker.device == "gpu" and not worker.fallback
        results = {"gpu": worker.gpu_name, "suites": {}}
        for label, regional, tracking, visual, fields in (
            ("ocr", False, False, False, False),
            ("regional_motion", True, True, False, False),
            ("ocr_visual", False, False, True, False),
            ("full_hybrid", True, True, True, True),
        ):
            worker.config = replace(worker.config, visual=visual)
            flags = {"tracking": tracking, "visual": visual, "fields": fields}
            synth = [row for series in synthetic for row in
                     measure_sequence(worker, "synthetic", regional, series, **flags)]
            screen = [row for scene in external for row in
                      measure_sequence(worker, "screenleak", regional, (scene,), **flags)]
            results["suites"][label] = {"synthetic": evaluate(synth, True), "screenleak": evaluate(screen, False),
                                         "rows": [*synth, *screen]}
        print(json.dumps(results, ensure_ascii=True, indent=2))
    finally:
        worker.close()


if __name__ == "__main__":
    main()
