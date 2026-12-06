"""Synthetic Stage 7 corpus and local OCR/masking evaluation."""
from argparse import ArgumentParser
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
from statistics import fmean
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from benchmark import Resources, receive
from config import OcrConfig
from masking import MaskPolicy
from ocr_worker import OcrWorker
from regional import RegionalConfig, region_view
import safe_frame
from safe_frame import CaptureSource, SafeFrameManager
from sensitive import cover, intersection_area
from sensitive_eval import Scores
from sensitive_rules import Category, Status

SIZE = (760, 410)
SIZES = (8, 10, 12, 14, 16, 20, 24)
FONTS = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
VALUES = (
    (Category.TCKN, "TCKN: ", "123 456 789 50", Status.VERIFIED),
    (Category.CARD, "Card: ", "4242 4242 4242 4242", Status.VERIFIED),
    (Category.IBAN, "IBAN: ", "TR12 0000 00A1 2B34 56CD E789 01", Status.VERIFIED),
    (Category.EMAIL, "E-posta: ", "demo+sg@example.invalid", Status.CANDIDATE),
    (Category.PHONE, "Telefon: ", "0500 000 00 31", Status.CANDIDATE),
    (Category.PASSWORD, "Şifre: ", "SyntheticPass-A19!", Status.SUSPECTED),
    (Category.API_KEY, "API_KEY: ", "Synthetic-Local-Stage7-Key-A1", Status.SUSPECTED),
)


@dataclass(frozen=True)
class Gold:
    category: Category
    text: str
    status: Status
    boxes: tuple[tuple[int, int, int, int], ...]


class Scene:
    def __init__(self, name, size=SIZE, *, theme="light"):
        self.name = name
        self.size = size
        self.theme = theme
        self.font_details = None
        self.background, self.surface, self.ink = {
            "light": ((226, 232, 239), (253, 253, 253), (21, 24, 30)),
            "dark": ((25, 36, 51), (40, 49, 67), (249, 247, 241)),
            "low": ((220, 224, 231), (236, 238, 242), (165, 169, 178)),
        }[theme]
        self.image = Image.new("RGB", size, self.background)
        self.draw = ImageDraw.Draw(self.image)
        self.gold = []
        self.normal = Image.new("1", size)

    def panel(self, title, x=16, y=12, w=720, h=385):
        self.draw.rectangle((x, y, x+w-1, y+h-1), fill=self.surface)
        self.draw.rectangle((x, y, x+w-1, y+28), fill=(65, 89, 117))
        self.draw.text((x+12,y+5), title, font=self.font("segoeui.ttf", 15), fill=(251, 251, 251))
        ImageDraw.Draw(self.normal).text((x+12,y+5), title, font=self.font("segoeui.ttf", 15), fill=1)

    @staticmethod
    def font(face, size):
        return ImageFont.truetype(str(FONTS / face), size)

    def ordinary(self, text, x, y, font):
        self.draw.text((x, y), text, font=font, fill=self.ink)
        ImageDraw.Draw(self.normal).text((x, y), text, font=font, fill=1)

    def field(self, item, x, y, font, *, offset=None, lines=None):
        category, label, value, status = item
        self.ordinary(label, x, y, font)
        left = x + (offset if offset is not None else round(self.draw.textlength(label, font=font)))
        boxes = []
        for i, line in enumerate(lines or (value,)):
            top = y + i * (font.size + 3)
            self.draw.text((left, top), line, font=font, fill=self.ink)
            a,b,c,d = self.draw.textbbox((left, top), line, font=font)
            a,b,c,d = max(0,a), max(0,b), min(self.size[0],c), min(self.size[1],d)
            if c > a and d > b:
                boxes.append((a,b,c-a,d-b))
        if boxes:
            self.gold.append(Gold(category, value, status, tuple(boxes)))

    def pixels(self):
        return cv2.cvtColor(np.asarray(self.image), cv2.COLOR_RGB2BGR)


def typography(split):
    titles = ("Tarayıcı • Başvuru", "Mobil ayarlar", "Örnek banka", "Posta", "Elektronik tablo",
              "Kod editörü ve terminal", "Çok pencereli masaüstü")
    for index, points in enumerate(SIZES):
        shift = 1 if split == "eval" else 0
        theme = ("light", "dark", "low")[(index + shift) % 3]
        face = ("segoeui.ttf", "consola.ttf", "arialbd.ttf", "calibri.ttf")[(index + shift) % 4]
        size = (900, 500) if index == 6 else SIZE
        scene = Scene(f"{split}-font-{points}", size, theme=theme)
        scene.font_details = {"face": face, "px": points}
        scene.panel(titles[(index + shift) % 7], w=size[0]-32, h=size[1]-24)
        if index == 6:
            scene.panel("Yardım ve seçenekler", 520, 220, 350, 230)
        font = scene.font(face, points)
        scene.ordinary(("localhost / başvuru", "Ağ › Hesaplar", "Hesaplar   |   İşlemler", "Gelen kutusu   |   Taslaklar",
                        "A                          B                         C", "main.py   |   PowerShell", "Oturum ve bağlantılar")[(index + shift) % 7],
                       39, 54, font)
        for row in range(3):
            item = VALUES[(index + shift * 3 + row) % len(VALUES)]
            if split == "eval" and item[0] == Category.EMAIL:
                item = (Category.EMAIL, "E-posta: ", "contact+eval@example.invalid", Status.CANDIDATE)
            scene.field(item, 39, 90 + 57 * row, font)
        scene.ordinary("Serial number: 4242 4242 4242 4242", 38, 310, font)
        scene.ordinary("Ürün kodu: 05000000031", 38, 345, font)
        yield scene


def motion(split):
    states = ("initial", "suffix", "middle", "unchanged", "scroll-y", "scroll-x", "move", "resize", "tab", "open", "close", "type", "clear")
    for i, state in enumerate(states):
        theme = "dark" if (split == "eval") != (state == "tab") else "light"
        scene = Scene(f"{split}-{state}", theme=theme)
        x = 28 + (76 if state in ("scroll-x", "move") else 0)
        y = 88 + (32 if state in ("scroll-y", "move") else 0)
        scene.panel("Örnek banka · Yerel oturum", w=630 if state == "resize" else 720)
        scene.ordinary("İşlem ve örnek metin   |   Beklemede", 35, 51, scene.font("segoeui.ttf", 17))
        f = scene.font("segoeui.ttf" if split == "dev" else "calibri.ttf", 21 if split == "dev" else 19)
        secret = "Synthetic-Local-Stage7-Key-A1" if i == 0 else "Synthetic-Local-Stage7-Key-B2"
        if split == "eval":
            secret = secret.replace("Stage7", "Eval7")
        if i >= 2:
            secret = secret.replace("Local", "Edited")
        if state == "type":
            secret += "-Typing"
        if state != "clear":
            scene.field((Category.API_KEY, "API_KEY: ", secret, Status.SUSPECTED), x, y, f,
                        offset=190 if state == "tab" else 105)
        lines = ("TR12 0000 00A1", "2B34 56CD", "E789 01") if state in ("resize", "open") else (
            ("TR12 0000 00A1 2B34", "56CD E789 01") if state in ("scroll-y", "move") else None)
        scene.field(VALUES[2], x, y+53, f, lines=lines)
        scene.field(VALUES[3], x, y+132, f)
        if state == "open":
            scene.panel("İkinci pencere", 402, 256, 334, 137)
            scene.field(VALUES[5], 422, 299, scene.font("arialbd.ttf", 16))
        if state == "tab":
            scene.field(VALUES[4], 500, 324, scene.font("segoeui.ttf", 16))
        if state == "resize":
            scene.field(VALUES[5], 620, 333, scene.font("arialbd.ttf", 16))
        yield scene


def scaled_scene(split):
    scene = next(typography(split))
    scene.name = f"{split}-dpi-150"
    scene.size = (1140, 615)
    scene.image = scene.image.resize(scene.size, Image.Resampling.BICUBIC)
    scene.normal = scene.normal.resize(scene.size, Image.Resampling.NEAREST)
    scene.gold = [replace(item, boxes=tuple((3*x//2, 3*y//2, (3*(x+w)+1)//2-3*x//2, (3*(y+h)+1)//2-3*y//2)
                                                  for x,y,w,h in item.boxes)) for item in scene.gold]
    return scene


def normalize(text):
    return "".join(c for c in text.casefold() if not c.isspace())


def measure(scene, output, findings, texts, series):
    dark = np.all(output.image == 0, axis=2)
    expected = np.zeros(dark.shape, bool)
    scores = {str(c): Scores() for c in Category}
    available = [hit for hit in findings if hit.status != Status.INVALID]
    recognized = covered = partial = status_matches = 0
    misses = []
    for gold in scene.gold:
        extent = cover(gold.boxes)
        nearby = sorted((item for item in texts if intersection_area(extent, item.bounds)),
                        key=lambda item: (item.bounds[1], item.bounds[0]))
        read = normalize(gold.text) in normalize(" ".join(item.text for item in nearby))
        recognized += read
        for box in gold.boxes:
            region_view(expected, box)[:] = True
        patches = [region_view(dark, box) for box in gold.boxes]
        masked = all(np.all(patch) for patch in patches)
        partial += not masked and any(np.any(patch) for patch in patches)
        covered += masked
        match = next((i for i, hit in enumerate(available) if hit.category == gold.category and
                      sum(intersection_area(hit.source_bounds, box) for box in gold.boxes) >=
                      0.8 * sum(w*h for _, _, w, h in gold.boxes)), None)
        if match is None:
            scores[gold.category].fn += 1
        else:
            scores[gold.category].tp += 1
            status_matches += available.pop(match).status == gold.status
        if not (read and masked and match is not None):
            misses.append({"category": gold.category, "read": read, "detected": match is not None, "masked": masked})
    for hit in available:
        scores[hit.category].fp += 1
    normal = np.asarray(scene.normal)
    return {"series": series, "scene": scene.name, "theme": scene.theme, "gold": len(scene.gold), "recognized": int(recognized),
            "covered": int(covered), "partial": int(partial), "uncovered": len(scene.gold) - int(covered) - int(partial),
            "status_matches": int(status_matches), "extra_fraction": float(np.mean(dark & ~expected)),
            "normal_covered": int(np.count_nonzero(normal & dark)), "normal_total": int(np.count_nonzero(normal)),
            "categories": {k: vars(v) for k,v in scores.items()}, "misses": misses}


def run(worker, scenes, regional, series, *, scale=1.0, padding=12, context=48, max_regions=8):
    manager = None
    source = None
    resource = Resources()
    observed, accepted = None, None
    original = safe_frame.analyze_sensitive

    def observe(frame_id, ocr, *args, **kwargs):
        nonlocal observed
        result = original(frame_id, ocr, *args, **kwargs)
        observed = result.findings, ocr.texts
        return result

    safe_frame.analyze_sensitive = observe
    ident = 0
    previous = None
    try:
        for scene in scenes:
            image = scene.pixels()
            if scene.size != source:
                source = scene.size
                box = (0,0,*source)
                manager = SafeFrameManager(CaptureSource(series, box, box), MaskPolicy(padding=padding),
                                           ocr_scale=scale, regional=RegionalConfig(context=context, enabled=regional,
                                                                                   max_regions=max_regions))
                accepted = None
                previous = None
            changed = int(np.count_nonzero(np.any(image != previous, axis=2))) if previous is not None else None
            previous = image
            arrived = perf_counter()
            attempts = []
            initial = manager.output().frame_id
            for _ in range(2):
                planning = perf_counter()
                plan = manager.plan(image)
                plan_ms = (perf_counter() - planning) * 1000
                if plan.regions == ():
                    break
                ident += 1
                assert manager.queue(ident, arrived, plan=plan) and manager.begin(ident)
                assert worker.submit(ident, perf_counter(), image, plan.regions, prepared=plan.regions is not None)
                scan = receive(worker, ident, resource)
                passed = manager.complete(scan)
                attempts.append({"kind": "region" if scan.regional else "full", "reason": plan.reason,
                                 "ocr_ms": scan.result.elapsed_ms, "accepted": passed, "crops": len(scan.result.input_sizes),
                                 "input_pixels": sum(w*h for w, h in scan.result.input_sizes), "plan_ms": plan_ms})
                if passed:
                    accepted = observed
                    break
            output = manager.output()
            if accepted is None or (attempts and not attempts[-1]["accepted"]):
                raise RuntimeError(f"Onay alınamadı {scene.name}")
            data = measure(scene, output, *accepted, series)
            data["attempts"] = attempts
            data["changed_pixels"] = changed
            data["e2e_ms"] = output.metrics.total_ms if output.frame_id != initial else None
            data["update_ms"] = output.metrics.update_ms if output.frame_id != initial else None
            data["preparation_ms"] = (output.metrics.times.approved - scan.finished_at) * 1000 if attempts else None
            print(json.dumps(data, ensure_ascii=True), flush=True)
    finally:
        safe_frame.analyze_sensitive = original
    print(json.dumps({"resources": series, **resource.result()}), flush=True)


def export_corpus(path, collection=None):
    path.mkdir(parents=True, exist_ok=True)
    annotations = []
    for split in ("dev", "eval"):
        scenes = (*typography(split), *motion(split), scaled_scene(split)) if collection is None else collection(split)
        for scene in scenes:
            scene.image.save(path / f"{scene.name}.png")
            annotations.append({"split": split, "file": f"{scene.name}.png", "theme": scene.theme, "size": scene.size,
                                "font": scene.font_details, "dpi_scale": 1.5 if "-dpi-" in scene.name else 1,
                                "expected": [vars(item) for item in scene.gold]})
    (path/"annotations.json").write_text(json.dumps(annotations, ensure_ascii=False, indent=2), encoding="utf-8")


def summarize(path):
    groups = {}
    resources = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        item = json.loads(line)
        if "resources" in item:
            resources[item.pop("resources")] = item
        else:
            groups.setdefault(item["series"], []).append(item)

    def mean(values):
        values = [value for value in values if value is not None]
        return round(fmean(values), 3) if values else None

    def metrics(score):
        return {**vars(score), **{key: round(getattr(score, key), 4) for key in ("precision", "recall", "f1")}}

    for name, rows in groups.items():
        counts = {str(category): Scores() for category in Category}
        for row in rows:
            for category, score in row["categories"].items():
                for key, count in score.items():
                    setattr(counts[category], key, getattr(counts[category], key) + count)
        total = Scores(*(sum(getattr(score, key) for score in counts.values()) for key in ("tp", "fp", "fn")))
        attempts = [attempt for row in rows for attempt in row["attempts"]]
        print(json.dumps({"series": name, "frames": len(rows), "score": metrics(total),
                          **{key: sum(row[key] for row in rows) for key in ("gold", "recognized", "covered", "status_matches")},
                          **{key: sum(row[key] for row in rows) for key in ("partial", "uncovered") if key in rows[0]},
                          "rejection_count": sum(not item["accepted"] for item in attempts),
                          "extra_fraction": mean(row["extra_fraction"] for row in rows),
                          "normal_fraction": round(sum(row["normal_covered"] for row in rows) /
                                                   sum(row["normal_total"] for row in rows), 4),
                          "jobs": len(attempts), "model_calls": sum(item["crops"] for item in attempts),
                          "full_jobs": sum(item["kind"] == "full" for item in attempts),
                          "regional_jobs": sum(item["kind"] == "region" for item in attempts),
                          "full_ocr_ms": mean(item["ocr_ms"] for item in attempts if item["kind"] == "full"),
                          "region_ocr_ms": mean(item["ocr_ms"] for item in attempts if item["kind"] == "region"),
                          **{key: mean(row[key] for row in rows) for key in ("e2e_ms", "update_ms", "preparation_ms")},
                          "categories": {key: metrics(value) for key, value in counts.items()},
                          **resources.get(name, {})}, ensure_ascii=True))


def main():
    parser = ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--export", type=Path)
    action.add_argument("--summary", type=Path)
    parser.add_argument("--variant", choices=("default", "scale", "geometry"), default="default")
    args = parser.parse_args()
    if args.export:
        export_corpus(args.export)
        return
    if args.summary:
        summarize(args.summary)
        return
    scale = 1.5 if args.variant == "scale" else 1.0
    with_worker = OcrWorker(OcrConfig(scale=scale))
    try:
        assert with_worker.submit(0, perf_counter(), next(typography("dev")).pixels())
        assert receive(with_worker, 0).result.error is None
        if args.variant == "geometry":
            for context in (24, 48, 80):
                run(with_worker, list(motion("dev"))[:7], True, f"dev-context-{context}", context=context)
            for padding in (0, 12, 20):
                scenes = [*typography("dev"), scaled_scene("dev")]
                run(with_worker, scenes, False, f"dev-padding-{padding}", padding=padding)
        else:
            for split in ("dev", "eval"):
                run(with_worker, (*typography(split), scaled_scene(split)), False, f"{split}-fonts", scale=scale)
                if args.variant == "default":
                    for regional in (False, True):
                        run(with_worker, motion(split), regional, f"{split}-motion-{'region' if regional else 'full'}")
    finally:
        with_worker.close()


if __name__ == "__main__":
    main()
