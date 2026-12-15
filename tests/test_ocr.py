from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from threading import Event
from time import perf_counter

import cv2
import numpy as np
import pytest

from config import OcrConfig
from metrics import FrameMetrics
from ocr import OcrEngine
from ocr_worker import OcrWorker
from preview import show_preview


@pytest.fixture
def frame():
    return np.zeros((80, 100, 3), np.uint8)


def page(*lines):
    return {
        "rec_texts": [text for text, _, _ in lines],
        "rec_scores": np.array([score for _, score, _ in lines], dtype=np.float32),
        "rec_polys": [np.array(polygon) for _, _, polygon in lines],
    }


def polygon(x=2, y=3):
    return ((x, y), (x + 10, y), (x + 10, y + 5), (x, y + 5))


def test_password_input_dots_can_be_located_when_ocr_only_reads_the_label():
    from masking import mask_frame
    from sensitive import analyze_sensitive

    frame = np.full((160, 400, 3), 255, np.uint8)
    for x in range(133, 194, 8):
        cv2.circle(frame, (x, 44), 2, (0, 0, 0), -1)
    filled = ((24, 31), (118, 31), (118, 58), (24, 58))
    empty = ((24, 100), (118, 100), (118, 127), (24, 127))
    engine = OcrEngine(loader=lambda: lambda _: [page(("Password:", .9, filled), ("Password:", .9, empty))])
    result = engine.scan(frame)
    assert result.error is None
    findings = analyze_sensitive(1, result, (400, 160))
    hit, = findings.findings
    assert hit.source_bounds == (131, 42, 61, 5)
    output = mask_frame(frame, findings, (400, 160)).image
    assert not np.any(output[42:47, 131:192])
    assert np.all(output[31:59, 24:118] == 255)
    assert np.all(output[100:128, 24:192] == 255)


def test_one_text_uses_confidence_and_four_corners(frame):
    points = ((2, 4), (12, 3), (14, 9), (3, 10))
    engine = OcrEngine(loader=lambda: lambda _: [page(("Test 12345", 0.94, points))])

    result = engine.scan(frame)

    hit, = result.texts
    assert hit.text == "Test 12345"
    assert hit.confidence == pytest.approx(0.94)
    assert hit.polygon == points
    assert hit.bounds == (2, 3, 13, 8)
    assert result.input_sizes == ((100, 80),)
    assert result.error is None
    assert "Test 12345" not in repr(result)


def test_multiple_texts_are_sorted_top_to_bottom(frame):
    engine = OcrEngine(loader=lambda: lambda _: [
        page(("Ankara 2026", 0.9, polygon(12, 20)), ("Test", 0.8, polygon()))
    ])

    assert [text.text for text in engine.scan(frame).texts] == ["Test", "Ankara 2026"]


def test_no_text_is_a_successful_prediction(frame):
    engine = OcrEngine(loader=lambda: lambda _: [page()])

    result = engine.scan(frame)

    assert result.texts == ()
    assert result.error is None


def test_invalid_image_is_reported_as_an_error():
    frame = np.zeros((80, 100), np.uint8)

    assert OcrEngine().scan(frame).error == "prediction"


def test_prediction_error_is_private_and_can_retry(frame, capsys):
    responses = iter([None, page(("Test", 0.9, polygon()))])

    def predict(_):
        response = next(responses)
        if response is None:
            raise RuntimeError("synthetic contents that must stay private")
        return [response]

    engine = OcrEngine(loader=lambda: predict)

    failed = engine.scan(frame)
    retried = engine.scan(frame)

    assert failed.error == "prediction" and failed.texts == ()
    assert retried.error is None and len(retried.texts) == 1
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""


def test_missing_local_models_is_distinct_from_no_text(frame):
    def missing():
        raise FileNotFoundError

    result = OcrEngine(loader=missing).scan(frame)

    assert result.error == "models_missing"
    assert result.model_load_ms is not None
    assert result.first_prediction_ms is None


def test_crop_coordinates_are_translated_into_source(frame):
    engine = OcrEngine(OcrConfig(padding=0), loader=lambda: lambda _: [page(("Test", 0.9, polygon()))])

    result = engine.scan(frame, [(40, 20, 30, 10)])

    assert result.texts[0].polygon == polygon(42, 23)
    assert result.texts[0].bounds == (42, 23, 11, 6)
    assert result.input_sizes == ((30, 10),)


def test_regions_outside_screen_are_clipped_or_skipped(frame):
    seen = []

    def predict(image):
        seen.append(image.shape)
        return [page(("Test", 0.9, ((-2, -2), (30, 0), (30, 30), (0, 30))))]

    engine = OcrEngine(OcrConfig(padding=0), loader=lambda: predict)
    result = engine.scan(frame, [(90, 70, 20, 30), (-5, -4, 10, 8), (110, 5, 6, 6)])

    assert seen == [(10, 10, 3), (4, 5, 3)]
    assert [item.bounds for item in result.texts] == [(0, 0, 5, 4), (90, 70, 10, 10)]


def test_context_padding_uses_available_pixels(frame):
    engine = OcrEngine(OcrConfig(padding=7), loader=lambda: lambda _: [page(("Test", 0.9, polygon()))])

    result = engine.scan(frame, [(14, 4, 20, 12)])

    assert result.input_sizes == ((34, 23),)
    assert result.texts[0].bounds == (9, 3, 11, 6)


def test_fractional_scale_uses_actual_new_dimensions(frame):
    points = ((3, 3), (18, 3), (18, 12), (3, 12))
    engine = OcrEngine(OcrConfig(padding=0, scale=1.5),
                       loader=lambda: lambda _: [page(("Test", 0.9, points))])

    result = engine.scan(frame, [(11, 20, 23, 13)])

    assert result.input_sizes == ((34, 20),)
    assert result.texts[0].polygon == ((13, 22), (23, 22), (23, 28), (13, 28))


def test_overlapping_crops_keep_highest_confidence_and_distinct_lines(frame):
    responses = iter([
        page(("Test", 0.75, polygon(12, 10)), ("Test", 0.86, polygon(12, 26))),
        page(("test", 0.97, polygon(3, 10))),
    ])
    engine = OcrEngine(OcrConfig(padding=0), loader=lambda: lambda _: [next(responses)])

    result = engine.scan(frame, [(10, 12, 40, 45), (20, 12, 40, 25)])

    assert [item.text for item in result.texts] == ["test", "Test"]
    assert result.texts[0].confidence == pytest.approx(0.97)
    assert result.texts[0].bounds == (23, 22, 11, 6)


@pytest.mark.parametrize("mode", ["gray", "otsu"])
def test_preprocessing_keeps_three_channels_and_expected_pixels(frame, mode):
    frame[20:40, 30:50] = (20, 150, 250)
    expected = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if mode == "otsu":
        _, expected = cv2.threshold(expected, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    def predict(image):
        np.testing.assert_array_equal(image, np.repeat(expected[:, :, None], 3, axis=2))
        return [page()]

    assert OcrEngine(OcrConfig(preprocessing=mode), loader=lambda: predict).scan(frame).error is None


def test_model_load_and_first_prediction_are_measured_once(frame):
    calls = []

    def load():
        calls.append("loaded")
        return lambda _: [page()]

    engine = OcrEngine(loader=load)
    first = engine.scan(frame)
    second = engine.scan(frame)

    assert calls == ["loaded"]
    assert first.model_load_ms is not None and first.first_prediction_ms == first.prediction_ms
    assert second.model_load_ms is None and second.first_prediction_ms is None
    assert second.elapsed_ms >= second.prediction_ms >= 0


def test_worker_keeps_result_with_original_frame_and_drops_busy_request(frame, monkeypatch):
    release = Event()

    def predict(_):
        assert release.wait(2)
        return [page(("Test", 0.9, polygon()))]

    monkeypatch.setattr("ocr_worker.ProcessPoolExecutor", lambda **_: ThreadPoolExecutor(max_workers=1))
    monkeypatch.setattr("ocr_worker._engine", OcrEngine(loader=lambda: predict))
    started = 50.0
    monkeypatch.setattr("ocr_worker.perf_counter", lambda: started)
    worker = OcrWorker(OcrConfig())
    try:
        assert worker.submit(8, started, frame)
        frame[:] = 255
        assert not worker.submit(9, started + 0.04, frame)
        assert worker.poll(10, started + 0.1) is None
        release.set()
        _, finished = worker.future.result(timeout=2)
        completed = worker.poll(11, max(finished, started + 0.1) + 0.1)

        assert completed.frame_id == 8
        assert completed.owns_image and not completed.image.flags.writeable
        assert not np.any(completed.image)
        assert completed.result.texts[0].polygon == polygon()
        assert completed.capture_fps == pytest.approx(20)
        assert not worker.busy
    finally:
        release.set()
        worker.close()


def test_preview_draws_ocr_on_its_input_image_without_mutating_it(frame, monkeypatch):
    displayed, keys = [], []
    monkeypatch.setattr("preview.cv2.imshow", lambda _, image: displayed.append(image))
    monkeypatch.setattr("preview.cv2.waitKey", lambda _: ord("o"))
    monkeypatch.setattr("preview.cv2.getWindowProperty", lambda *_: 1)
    metrics = FrameMetrics(1, 1, 2, 30, 0, 0)
    monitor = {"width": 1200, "height": 800}

    assert show_preview(frame, [], metrics, monitor, ocr_status="OCR kare #8",
                        text_polygons=(polygon(20, 10),), handle_key=keys.append)

    assert keys == [ord("o")]
    np.testing.assert_array_equal(displayed[0][76 + 10, 20], (0, 170, 255))
    assert not np.any(frame)


def test_dead_process_is_reported_and_next_scan_restarts_it(frame, monkeypatch):
    class DeadProcess:
        def submit(self, *_):
            future = Future()
            future.set_exception(BrokenProcessPool())
            return future

        def shutdown(self, **_):
            pass

    executors = iter([DeadProcess(), ThreadPoolExecutor(max_workers=1)])
    monkeypatch.setattr("ocr_worker.ProcessPoolExecutor", lambda **_: next(executors))
    monkeypatch.setattr("ocr_worker._engine", OcrEngine(loader=lambda: lambda _: [page()]))
    worker = OcrWorker(OcrConfig())
    try:
        assert worker.submit(1, perf_counter(), frame)
        assert worker.poll(2, perf_counter()).result.error == "worker"
        assert worker.submit(3, perf_counter(), frame)
        worker.future.result(timeout=2)
        assert worker.poll(4, perf_counter()).result.error is None
    finally:
        worker.close()
