"""Stage 8 synthetic corpus and replay of the annotated Stage 7 corpus."""
from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from benchmark import receive
from config import OcrConfig
from ocr_worker import OcrWorker
from robustness import Scene, VALUES, export_corpus, motion, run, scaled_scene, typography
from sensitive_rules import Category, Status

ROOT = Path(__file__).resolve().parent
STEPS = ("start", "one-edit", "two-edits", "unchanged", "four-edits", "large", "separate-label", "clear")


def new_scenes(split):
    is_eval = split == "eval"
    size = (1040, 570) if is_eval else (920, 520)
    face, font_size = ("calibri.ttf", 23) if is_eval else ("segoeui.ttf", 25)
    x_left, x_right = (44, 554) if is_eval else (30, 484)
    y_top, y_bottom = (89, 335) if is_eval else (81, 303)
    partner = "Orbit" if is_eval else "Canary"
    for index, name in enumerate(STEPS):
        scene = Scene(f"{split}-stage8-{name}", size, theme="dark" if name == "large" or is_eval else "light")
        scene.font_details = {"face": face, "px": font_size}
        scene.panel("Dağıtım ayarları" if is_eval else "Yerel sınama paneli", w=size[0]-32, h=size[1]-30)
        font = scene.font(face, font_size)
        scene.ordinary("Geliştirme ortamı   /   Yapılandırma", x_left, 48, font)
        edits = 1 if index == 1 else 2 if index in (2, 3) else 4 if index >= 4 else 0
        for field_index, (category, label, root, x, y) in enumerate((
            (Category.API_KEY, "API token: ", "-Sample-", x_left, y_top),
            (Category.PASSWORD, "Parola: ", "LocalSecret", x_right, y_top),
            (Category.PASSWORD, "Şifre: ", "FakeRunner", x_left, y_bottom),
            (Category.API_KEY, "api-key: ", "-Sandbox-", x_right, y_bottom),
        )):
            if name == "clear" and field_index == 0:
                scene.ordinary(label, x, y, font)
                continue
            value = f"{partner}{root}{'B2' if field_index < edits else 'A1'}"
            offset = 208 if name == "separate-label" and field_index == 0 else None
            scene.field((category, label, value, Status.SUSPECTED), x, y, font, offset=offset)

        for item, x, y in ((VALUES[0], x_left, y_top + 58), (VALUES[1], x_right, y_top + 58),
                           (VALUES[2], x_left, y_top + 116), (VALUES[3], x_left, y_bottom + 61),
                           (VALUES[4], x_right, y_bottom + 61)):
            scene.field(item, x, y, font)
        if name in ("separate-label", "clear"):
            scene.ordinary("API key:", x_left, y_bottom + 112, font)
            scene.ordinary("build 2026 local", x_left + 210, y_bottom + 112, font)
            scene.ordinary("Product code: 05000000031", x_right, y_bottom + 112, scene.font(face, 20))
        yield scene


def existing(split, scenes):
    path = ROOT / "stage7_dataset"
    annotations = {item["file"]: item for item in json.loads((path / "annotations.json").read_text(encoding="utf-8"))}
    for scene in scenes:
        name = scene.name + ".png"
        ground_truth = json.loads(json.dumps([vars(item) for item in scene.gold]))
        if annotations[name]["split"] != split or annotations[name]["expected"] != ground_truth:
            raise ValueError(f"Anotasyon uyuşmazlığı {name}")
        with Image.open(path / name) as file:
            stored = file.convert("RGB")
        if not np.array_equal(np.asarray(scene.image), np.asarray(stored)):
            raise ValueError(f"Piksel uyuşmazlığı {name}")
        scene.image = stored
        yield scene


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--suite", choices=("existing", "new", "cost"), default="new")
    parser.add_argument("--split", choices=("dev", "eval", "both"), default="both")
    args = parser.parse_args()
    if args.export:
        export_corpus(args.export, collection=new_scenes)
        return
    splits = ("dev", "eval") if args.split == "both" else (args.split,)
    worker = OcrWorker(OcrConfig())
    try:
        assert worker.submit(0, perf_counter(), next(new_scenes("dev")).pixels())
        assert receive(worker, 0).result.error is None
        for split in splits:
            if args.suite == "existing":
                run(worker, existing(split, (*typography(split), scaled_scene(split))), False, f"{split}-fonts")
                for regional in (False, True):
                    run(worker, existing(split, motion(split)), regional, f"{split}-motion-{'region' if regional else 'full'}")
            elif args.suite == "new":
                for regional in (False, True):
                    run(worker, new_scenes(split), regional, f"{split}-new-{'region' if regional else 'full'}")
            else:
                run(worker, new_scenes(split), True, f"{split}-cost-one", max_regions=1)
    finally:
        worker.close()


if __name__ == "__main__":
    main()
