from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
import json
import os
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
from PIL import Image
import pytest

from config import OcrConfig
from ocr import OcrEngine, OcrResult
from ocr_worker import OcrReply, OcrWorker
from regional import RegionalConfig, region_view
from robustness import motion, scaled_scene, typography
from safe_frame import CaptureSource, SafeFrameManager
from sensitive_rules import Category
from stage8_benchmark import existing, new_scenes


@pytest.mark.parametrize("failure", ["init", "prediction", "oom", "crash", "timeout"])
def test_gpu_failure_rejects_the_job_and_sticks_to_cpu(monkeypatch, failure):
    class Executor:
        def __init__(self, *, initargs, **_):
            self.device = initargs[0].device
            self.closed = False
            executors.append(self)

        def submit(self, *_):
            return Future()

        def shutdown(self, **_):
            self.closed = True

    executors = []
    monkeypatch.setattr("ocr_worker.gpu_python", lambda: Path("gpu-python.exe"))
    monkeypatch.setattr("ocr_worker.ProcessPoolExecutor", Executor)
    worker = OcrWorker(OcrConfig(device="gpu"))
    image = np.full((12, 20, 3), 255, np.uint8)
    manager = SafeFrameManager(CaptureSource("synthetic", (0, 0, 20, 12), (0, 0, 20, 12)))
    try:
        worker.prepare()
        warm = worker.future
        worker.prepare()
        assert worker.future is warm and worker.preparing
        assert not worker.submit(1, perf_counter(), image)
        assert manager.output().frame_id is None and not np.any(manager.output().image)
        warm.set_result((OcrReply(-1, OcrResult(error="init" if failure == "init" else None)), perf_counter()))
        assert worker.poll(1, perf_counter()) is None
        if failure != "init":
            now = perf_counter()
            assert manager.queue(1, now) and manager.begin(1)
            assert worker.submit(1, now, image)
            failed = worker.future
            if failure == "prediction":
                failed.set_result((OcrReply(1, OcrResult(error="prediction")), perf_counter()))
            elif failure == "oom":
                def exhausted(_image):
                    raise MemoryError("controlled GPU allocation failure")

                result = OcrEngine(loader=lambda: exhausted).scan(image)
                assert result.error == "prediction"
                failed.set_result((OcrReply(1, result), perf_counter()))
            elif failure == "crash":
                failed.set_exception(BrokenProcessPool())
            else:
                worker.started -= 100
            scan = worker.poll(2, perf_counter())
            assert scan.frame_id == 1 and scan.result.error and not manager.complete(scan)
            if failure == "timeout":
                failed.set_result((OcrReply(1, OcrResult(input_sizes=((20, 12),))), perf_counter()))
                assert worker.poll(2, perf_counter()) is None
        assert manager.output().frame_id is None and not np.any(manager.output().image)
        assert worker.device == "cpu" and worker.fallback and executors[0].closed
        worker.prepare()
        now = perf_counter()
        assert manager.queue(3, now) and manager.begin(3)
        assert worker.submit(3, now, image)
        assert [executor.device for executor in executors] == ["gpu", "cpu"]
        worker.future.set_result((OcrReply(3, OcrResult(input_sizes=((20, 12),))), perf_counter()))
        assert manager.complete(worker.poll(4, perf_counter())) and manager.output().frame_id == 3
    finally:
        worker.close()


def test_auto_ocr_falls_back_without_a_gpu_runtime(monkeypatch):
    monkeypatch.setattr("ocr_worker.gpu_python", lambda: None)
    worker = OcrWorker(OcrConfig(device="auto"))
    worker.prepare()
    assert worker.device == "cpu" and worker.fallback and not worker.busy
    worker.close()


def test_close_during_gpu_warmup_stops_the_single_worker(monkeypatch):
    class Process:
        pid = 8
        stopped = False

        def is_alive(self):
            return not self.stopped

        def terminate(self):
            self.stopped = True

    process = Process()

    class Executor:
        def __init__(self, *, mp_context, **_):
            mp_context.process = process

        def submit(self, *_):
            return Future()

        def shutdown(self, *, wait, cancel_futures):
            assert process.stopped and wait and cancel_futures

    monkeypatch.setattr("ocr_worker.gpu_python", lambda: Path("gpu-python.exe"))
    monkeypatch.setattr("ocr_worker.ProcessPoolExecutor", Executor)
    worker = OcrWorker(OcrConfig(device="auto"))
    worker.prepare()
    assert worker.preparing and worker.busy
    worker.close()
    assert process.stopped and not worker.busy and worker.executor is None


def _receive(worker, ident):
    deadline = perf_counter() + 95
    while worker.busy and perf_counter() < deadline:
        scan = worker.poll(ident, perf_counter())
        if scan is not None:
            return scan
        sleep(0.01)
    assert not worker.busy, "OCR işçisi yanıt vermedi"
    return None


def _replay(worker, scenes, regional):
    manager = None
    mask_count = 0
    for index, scene in enumerate(scenes, start=1):
        image = scene.pixels()
        bounds = (0, 0, *scene.size)
        if manager is None or manager.source.size != scene.size:
            manager = SafeFrameManager(CaptureSource("synthetic", bounds, bounds),
                                       regional=RegionalConfig(enabled=regional))
        for attempt in (0, 1):
            ident = 2 * index + attempt
            plan = manager.plan(image)
            if plan.regions == ():
                break
            now = perf_counter()
            assert manager.queue(ident, now, plan=plan) and manager.begin(ident)
            assert worker.submit(ident, now, image, plan.regions, prepared=plan.regions is not None)
            scan = _receive(worker, ident)
            assert scan is not None and scan.result.error is None, scene.name
            if manager.complete(scan):
                break
        else:
            pytest.fail(f"Tam taramayla da onaylanamadı: {scene.name}")
        output = manager.output()
        assert output.frame_id is not None
        for gold in scene.gold:
            assert all(not np.any(region_view(output.image, box)) for box in gold.boxes), (scene.name, gold.category)
            mask_count += 1
    return mask_count


def _stage8_eval():
    path = Path(__file__).resolve().parents[1] / "stage8_dataset"
    annotations = {row["file"]: row for row in json.loads((path / "annotations.json").read_text("utf-8"))}
    scenes = list(new_scenes("eval"))
    for scene in scenes:
        name = scene.name + ".png"
        assert annotations[name]["expected"] == json.loads(json.dumps([vars(value) for value in scene.gold]))
        with Image.open(path / name) as stored:
            np.testing.assert_array_equal(np.asarray(stored), np.asarray(scene.image))
    return scenes


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_recorded_corpus_masks_through_production_worker(device):
    if os.environ.get("SSG_TEST_OCR_CORPUS") not in (device, "all"):
        pytest.skip("SSG_TEST_OCR_CORPUS ile yerel OCR regresyonunu seçin")
    worker = OcrWorker(OcrConfig(device=device))
    try:
        worker.prepare()
        _receive(worker, -1)
        assert worker.device == device and not worker.fallback
        fonts = list(existing("eval", (*typography("eval"), scaled_scene("eval"))))
        font = next(scene for scene in fonts if scene.name == "eval-font-12")
        assert any(value.category == Category.PASSWORD for value in font.gold)
        assert _replay(worker, fonts, False) == 24
        stage8 = _stage8_eval()
        for regional in (False, True):
            assert _replay(worker, list(existing("eval", motion("eval"))), regional) == 41
            assert _replay(worker, stage8, regional) == 71
        assert worker.device == device and not worker.fallback
    finally:
        worker.close()
