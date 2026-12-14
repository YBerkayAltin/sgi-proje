"""Explain OCR differences on synthetic inputs, including the live IBAN transition."""
from argparse import ArgumentParser
from difflib import SequenceMatcher
import json
from time import perf_counter, sleep

import numpy as np

from config import OcrConfig
from ocr_worker import OcrWorker
from regional import RegionalConfig, region_view
from robustness import motion, typography
from safe_frame import CaptureSource, SafeFrameManager
from stage10b_live import SIZE, source_scene


def poll(worker, sequence, *, timeout=95):
    until = perf_counter()+timeout
    while worker.busy and perf_counter() < until:
        result = worker.poll(sequence, perf_counter())
        if result is not None:
            return result
        sleep(.01)
    assert not worker.busy
    return None


def compare_text(cpu, gpu):
    unused = list(gpu)
    exact = changed = 0
    edges = []
    characters = []
    for left in cpu:
        x, y, w, h = left["box"]
        def overlap(right):
            a,b,c,d = right["box"]
            shared = max(0,min(x+w,a+c)-max(x,a))*max(0,min(y+h,b+d)-max(y,b))
            return shared/(w*h+c*d-shared)
        right = max(unused, key=overlap, default=None)
        if right is None or overlap(right) < .35:
            continue
        unused.remove(right)
        shift = max(abs(a-b) for a,b in zip(left["box"],right["box"]))
        exact += shift == 0
        changed += left["text"] != right["text"]
        edges.append(shift)
        characters.append(SequenceMatcher(None,left["text"],right["text"],autojunk=False).ratio())
    return {"matched_boxes": len(edges), "exact_boxes": exact, "different_text": changed,
            "max_coordinate_delta": max(edges, default=None), "min_text_similarity": min(characters, default=None),
            "cpu_blocks": len(cpu), "gpu_blocks": len(gpu)}


def run(device, *, stage10c=False):
    scenes = {item.name:item for item in motion("dev")}
    font = next(item for item in typography("eval") if item.name == "eval-font-12")
    previous, _ = source_scene(scenes["dev-clear"], 3)
    scroll, _ = source_scene(scenes["dev-scroll-y"], 4)
    cases = [("scroll_regional", (previous, scroll), True),
             ("scroll_full", (scroll,), False), ("eval_font_12", (font,), False)]
    if stage10c:
        for token in (11, 15, 23, 27):
            burst, _ = source_scene(scenes["dev-scroll-y"], token, offset=(25, 100+((token-10) % 12)*12))
            cases.append((f"burst_{token}_full", (burst,), False))
    worker = OcrWorker(OcrConfig(device=device))
    result = {}
    try:
        worker.prepare()
        poll(worker,0)
        assert worker.device == device and not worker.fallback
        for name, sequence, regional in cases:
            bounds = (0,0,*sequence[0].size)
            manager = SafeFrameManager(CaptureSource("synthetic",bounds,bounds),
                                       regional=RegionalConfig(enabled=regional))

            def scan_scene(ident, scene):
                image = scene.pixels()
                if scene.size == SIZE:
                    image[2:18,2:18] = (24,21,252)
                    image[-18:-2,-18:-2] = (65,235,10)
                plan = manager.plan(image)
                now = perf_counter()
                assert manager.queue(ident,now,plan=plan) and manager.begin(ident)
                assert worker.submit(ident,now,image,plan.regions,prepared=plan.regions is not None)
                scan = poll(worker,ident)
                assert scan is not None and scan.result.error is None
                accepted = manager.complete(scan)
                return {"plan": plan.reason, "accepted": accepted, "held_frame": manager.output().frame_id,
                        "uncovered": [str(g.category) for g in scene.gold if any(
                            np.any(region_view(manager.output().image,b)) for b in g.boxes)] if accepted else None,
                        "texts": [{"text":t.text,"box":t.bounds} for t in scan.result.texts]}

            for ident, scene in enumerate(sequence, 1):
                result[name] = scan_scene(ident, scene)
            attempt = result[name]
            if stage10c and regional and not attempt["accepted"]:
                assert attempt["held_frame"] == ident - 1
                result[name] = scan_scene(ident + 1, scene)
                assert result[name]["plan"] == "recovery"
                result[name]["regional_attempt"] = attempt
            if stage10c and regional:
                assert attempt["plan"] == "regional"
        return result
    finally:
        worker.close()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--stage10c", action="store_true")
    args = parser.parse_args()
    cpu, gpu = run("cpu", stage10c=args.stage10c), run("gpu", stage10c=args.stage10c)
    print(json.dumps({key:{"cpu":cpu[key], "gpu":gpu[key],
                           "comparison":compare_text(cpu[key].get("regional_attempt", cpu[key])["texts"],
                                                     gpu[key].get("regional_attempt", gpu[key])["texts"])} for key in cpu},
                     ensure_ascii=False, indent=2))
    if args.stage10c and any(not row["accepted"] or row["uncovered"]
                             for rows in (cpu, gpu) for name, row in rows.items() if name != "eval_font_12"):
        raise SystemExit(1)
