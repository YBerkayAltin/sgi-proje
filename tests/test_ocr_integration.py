import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from config import OcrConfig
from benchmark import receive
from masking import MaskPolicy
from ocr import DETECTION_MODEL, MODEL_ROOT, RECOGNITION_MODEL, OcrEngine
from ocr_worker import OcrWorker, Scan
from regional import RegionalConfig, region_view
from robustness import motion
from safe_frame import CaptureSource, SafeFrameManager
from sensitive_rules import Category
from stage8_benchmark import existing


def test_real_cpu_ocr_reads_synthetic_text_and_maps_crop_coordinates():
    if not all((MODEL_ROOT / f"{name}_infer" / "inference.pdiparams").is_file()
               for name in (DETECTION_MODEL, RECOGNITION_MODEL)):
        pytest.skip("Yerel OCR modelleri henüz kurulmadı.")

    canvas = Image.new("RGB", (840, 390), "white")
    draw = ImageDraw.Draw(canvas)
    font_file = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "segoeui.ttf"
    if not font_file.is_file():
        pytest.skip("Windows Segoe UI test yazı tipi bulunamadı.")
    font = ImageFont.truetype(str(font_file), size=36)
    examples = ("Merhaba Dünya", "Test 12345", "SensitiveScreenGuard", "Ankara 2026")
    for index, text in enumerate(examples):
        draw.text((100, 50 + index * 75), text, font=font, fill="black")

    frame = np.array(canvas)
    engine = OcrEngine(OcrConfig(padding=15))
    full = engine.scan(frame)
    assert full.error is None
    assert [item.text for item in full.texts] == list(examples)
    assert full.model_load_ms is not None and full.first_prediction_ms is not None
    assert full.input_sizes == ((840, 390),)

    cropped = engine.scan(frame, [(90, 117, 240, 55)])
    assert cropped.error is None
    hit, = cropped.texts
    assert hit.text == "Test 12345"
    assert hit.confidence > 0.8
    assert hit.bounds == pytest.approx(full.texts[1].bounds, abs=15)
    assert all(90 <= x < 380 and 105 <= y < 180 for x, y in hit.polygon)
    assert cropped.model_load_ms is None and cropped.first_prediction_ms is None
    assert cropped.input_sizes == ((270, 85),)


def test_real_ocr_masks_changed_suffix_and_preserves_other_masks():
    if not all((MODEL_ROOT / f"{name}_infer" / "inference.pdiparams").is_file()
               for name in (DETECTION_MODEL, RECOGNITION_MODEL)):
        pytest.skip("Yerel OCR modelleri henüz kurulmadı.")
    if not (Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "segoeui.ttf").is_file():
        pytest.skip("Windows Segoe UI test yazı tipi bulunamadı.")

    scenes = motion("dev")
    first, second = next(scenes), next(scenes)
    bounds = (0, 0, *first.size)
    manager = SafeFrameManager(CaptureSource("synthetic", bounds, bounds), MaskPolicy(), regional=RegionalConfig())
    engine = OcrEngine()

    for ident, scene in enumerate((first, second), 1):
        image = scene.pixels()
        plan = manager.plan(image)
        regional = plan.regions is not None
        assert regional == (ident == 2)
        assert manager.queue(ident, perf_counter(), plan=plan) and manager.begin(ident)
        result = engine.scan(image, plan.regions, prepared=regional)
        assert result.error is None
        assert manager.complete(Scan(ident, image, regional, result, None))
        output = manager.output()
        assert output.frame_id == ident
        assert all(not np.any(region_view(output.image, box)) for gold in scene.gold for box in gold.boxes)
        np.testing.assert_array_equal(output.image[0, 0], image[0, 0])


def test_real_ocr_masks_the_previously_missed_api_key_in_the_recorded_frame():
    if not all((MODEL_ROOT / f"{name}_infer" / "inference.pdiparams").is_file()
               for name in (DETECTION_MODEL, RECOGNITION_MODEL)):
        pytest.skip("Yerel OCR modelleri henüz kurulmadı.")
    if not all((Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / name).is_file()
               for name in ("segoeui.ttf", "calibri.ttf")):
        pytest.skip("Windows test yazı tipleri bulunamadı.")

    scene = next(scene for scene in motion("eval") if scene.name == "eval-tab")
    scene, = existing("eval", (scene,))
    key, = (value for value in scene.gold if value.category == Category.API_KEY)
    image = scene.pixels()
    bounds = (0, 0, *scene.size)
    manager = SafeFrameManager(CaptureSource("synthetic", bounds, bounds))
    assert manager.queue(1, perf_counter()) and manager.begin(1)
    result = OcrEngine().scan(image)
    assert manager.complete(Scan(1, image, False, result, None))
    assert all(not np.any(region_view(manager.output().image, box)) for box in key.boxes)


def test_dead_worker_retains_the_previous_approval_and_can_restart():
    bounds = (0, 0, 120, 60)
    image = np.full((60, 120, 3), 150, np.uint8)
    manager = SafeFrameManager(CaptureSource("synthetic", bounds, bounds))
    from ocr import OcrResult

    assert manager.queue(1, perf_counter()) and manager.begin(1)
    assert manager.complete(Scan(1, image, False, OcrResult(input_sizes=((120, 60),)), None))
    prior = manager.output()
    worker = OcrWorker(OcrConfig())
    try:
        assert manager.queue(2, perf_counter()) and manager.begin(2)
        assert worker.submit(2, perf_counter(), 255-image)
        process, = worker.executor._processes.values()
        process.terminate()
        process.join(8)
        assert not process.is_alive()
        failed = receive(worker, 2)
        assert failed.result.error == "worker"
        assert not manager.complete(failed)
        assert manager.output().image is prior.image

        assert worker.submit(3, perf_counter(), image, ())
        replacement = receive(worker, 3)
        assert replacement.frame_id == 3 and replacement.result.error is None
        assert next(iter(worker.executor._processes)) != process.pid
    finally:
        worker.close()
