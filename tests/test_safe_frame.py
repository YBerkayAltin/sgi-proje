from concurrent.futures import Future
from dataclasses import replace
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest

import main
from config import AppConfig, OcrConfig
from masking import MaskPolicy, MaskResult
from ocr import OcrEngine, OcrResult
from ocr_worker import OcrReply, OcrWorker, Scan
from safe_frame import CaptureSource, FrameState, SafeFrameManager
from sensitive import SensitiveResult
from sensitive_eval import block


SOURCE = CaptureSource("display A", (0, 0, 120, 90), (0, 0, 120, 90))
PRIVATE = (18, 16, 21, 12)
TEXT = "Parola: DemoStageFour!"


def frame(color=61, source=SOURCE):
    width, height = source.size
    return np.full((height, width, 3), color, np.uint8)


def scan(frame_id=1, color=61, *, source=SOURCE, texts=(), error=None, regional=False):
    return Scan(frame_id, frame(color, source), regional, OcrResult(texts, input_sizes=(source.size,), error=error), None)


def begin(manager, frame_id=1, captured=None):
    assert manager.queue(frame_id, perf_counter() if captured is None else captured)
    assert manager.state is FrameState.WAITING
    assert manager.begin(frame_id)


@pytest.fixture
def manager():
    return SafeFrameManager(SOURCE, MaskPolicy(padding=0))


def test_initial_waiting_and_active_ocr_show_black(manager):
    initial = manager.output()
    assert initial.state is FrameState.WAITING
    assert initial.frame_id is None and initial.metrics is None
    assert not np.any(initial.image) and not initial.image.flags.writeable
    assert manager.queue(1, perf_counter())
    assert not manager.begin(2)
    assert manager.output().image is initial.image
    assert manager.begin(1)
    output = manager.output()
    assert output.state is FrameState.ANALYZING and output.pending_id == 1
    assert output.image is initial.image


def test_unrequested_or_unstarted_ocr_result_is_rejected(manager):
    assert not manager.complete(scan())
    assert manager.state is FrameState.STALE and not np.any(manager.output().image)
    assert manager.queue(2, perf_counter())
    assert not manager.complete(scan(2))
    assert not np.any(manager.output().image)


def test_only_the_exact_processed_snapshot_is_exposed(manager):
    begin(manager)
    submitted = scan(texts=(block(TEXT, PRIVATE),))
    raw_before = submitted.image.copy()

    assert manager.complete(submitted)

    expected = raw_before.copy()
    expected[16:28, 18:39] = 0
    output = manager.output()
    assert output.state is FrameState.PROCESSED and output.frame_id == 1
    assert output.metrics.mask_count == 1 and not output.image.flags.writeable
    assert not np.shares_memory(output.image, submitted.image)
    np.testing.assert_array_equal(output.image, expected)
    np.testing.assert_array_equal(submitted.image, raw_before)


def test_waiting_preserves_approved_pixels_while_new_captures_are_dropped(manager):
    begin(manager)
    assert manager.complete(scan(texts=(block(TEXT, PRIVATE),)))
    previous = manager.output()

    begin(manager, 2)
    assert not manager.queue(3, perf_counter())
    assert not manager.queue(4, perf_counter())
    while_pending = manager.output()
    assert while_pending.frame_id == 1 and while_pending.pending_id == 2
    assert while_pending.image is previous.image
    assert while_pending.metrics is previous.metrics
    assert manager.complete(scan(2, color=213))
    assert manager.output().frame_id == 2 and np.all(manager.output().image == 213)


@pytest.mark.parametrize("has_previous", [False, True])
@pytest.mark.parametrize(("stage", "failure"), [
    ("ocr", "OCR"), ("detection", "tespit"), ("mask", "maskeleme"),
])
def test_errors_keep_previous_approved_image_or_black(manager, has_previous, stage, failure, monkeypatch):
    if has_previous:
        begin(manager)
        assert manager.complete(scan())
    previous = manager.output()
    begin(manager, 2)

    def broken(*_):
        raise RuntimeError("raw value must not reach the output")

    if stage == "detection":
        monkeypatch.setattr("safe_frame.analyze_sensitive", broken)
    if stage == "mask":
        monkeypatch.setattr("safe_frame.mask_frame", broken)
    submitted = scan(2, color=243, texts=(block(TEXT, PRIVATE),), error="prediction" if stage == "ocr" else None)

    assert not manager.complete(submitted)

    current = manager.output()
    assert current.state is FrameState.FAILED and current.failure == failure
    assert current.frame_id == previous.frame_id and current.image is previous.image
    assert np.all(current.image == (61 if has_previous else 0))


@pytest.mark.parametrize("reported", [1, 3])
def test_wrong_and_old_response_ids_cannot_replace_previous_approval(manager, reported):
    begin(manager)
    assert manager.complete(scan())
    begin(manager, 2)
    assert not manager.complete(scan(reported, color=231))
    assert manager.state is FrameState.STALE
    assert manager.output().frame_id == 1
    assert np.all(manager.output().image == 61)
    assert not manager.queue(2, perf_counter())


@pytest.mark.parametrize("source", [
    CaptureSource("display A", (0, 0, 100, 70), (0, 0, 100, 70)),
    CaptureSource("display B", SOURCE.monitor_bounds, SOURCE.region),
    CaptureSource("display A", (0, 0, 180, 140), SOURCE.region),
    CaptureSource("display A", SOURCE.monitor_bounds, (3, -1, *SOURCE.size)),
])
def test_source_change_clears_previous_image_and_rejects_in_flight_result(manager, source):
    begin(manager)
    assert manager.complete(scan())
    begin(manager, 2)

    manager.change_source(source)

    output = manager.output()
    assert output.state is FrameState.STALE and output.frame_id is None
    assert output.image.shape == (source.size[1], source.size[0], 3)
    assert not np.any(output.image)
    assert not manager.complete(scan(2))
    assert not np.any(manager.output().image)
    begin(manager, 3)
    assert manager.complete(scan(3, color=137, source=source))
    assert np.all(manager.output().image == 137)


def test_returning_to_same_source_does_not_revive_invalidated_frame(manager):
    begin(manager)
    manager.change_source(None)
    manager.change_source(SOURCE)

    assert not manager.complete(scan())
    assert not np.any(manager.output().image)


def test_wrong_image_shape_is_rejected_even_with_matching_id(manager):
    begin(manager)
    submitted = replace(scan(), image=frame()[:-1])

    assert not manager.complete(submitted)
    assert manager.state is FrameState.STALE
    assert not np.any(manager.output().image)


@pytest.mark.parametrize(("regional", "input_sizes"), [
    (True, (SOURCE.size,)), (False, ((40, 20),)), (False, ()), (False, (SOURCE.size, SOURCE.size)),
])
def test_full_frame_ocr_coverage_is_required_for_approval(manager, regional, input_sizes):
    begin(manager)
    submitted = replace(scan(regional=regional), result=OcrResult(input_sizes=input_sizes))

    assert not manager.complete(submitted)
    assert manager.state is FrameState.STALE
    assert not np.any(manager.output().image)


@pytest.mark.parametrize("texts", [(), (block("A plain synthetic message", PRIVATE),)])
def test_success_with_no_sensitive_data_gets_a_separate_processed_image(manager, texts):
    begin(manager)
    submitted = scan(texts=texts)

    assert manager.complete(submitted)

    output = manager.output()
    assert output.metrics.mask_count == 0 and output.frame_id == 1
    assert np.all(output.image == 61) and not np.shares_memory(output.image, submitted.image)


def test_bad_ocr_text_geometry_cannot_be_silently_omitted(manager):
    begin(manager)
    submitted = scan(texts=(block(TEXT, (4, 10, 0, 12)),))

    assert not manager.complete(submitted)
    assert manager.output().failure == "tespit"
    assert not np.any(manager.output().image)


def test_wrong_detection_id_is_rejected_before_masking(manager, monkeypatch):
    begin(manager)
    monkeypatch.setattr("safe_frame.analyze_sensitive", lambda *_, **__: SensitiveResult(99, (), 0))

    assert not manager.complete(scan())
    assert manager.state is FrameState.STALE and not np.any(manager.output().image)


def test_masking_cannot_approve_an_alias_of_the_raw_frame(manager, monkeypatch):
    begin(manager)
    monkeypatch.setattr("safe_frame.mask_frame", lambda image, *_: MaskResult(image.view(), 0, 0))

    assert not manager.complete(scan())
    assert manager.output().failure == "maskeleme"
    assert not np.any(manager.output().image)


@pytest.mark.parametrize("worker_owned", [False, True])
def test_only_the_worker_owned_immutable_scan_is_reused_for_raw_coverage(manager, worker_owned):
    begin(manager)
    incoming = replace(scan(texts=(block("fake@example.invalid", PRIVATE),)), owns_image=worker_owned)
    incoming.image.setflags(write=False)

    assert manager.complete(incoming)
    assert (manager.approved.raw is incoming.image) == worker_owned
    assert not np.shares_memory(manager.output().image, incoming.image)
    assert not np.any(manager.output().image[16:28, 18:39])


@pytest.mark.parametrize("scale", [0.75, 2])
def test_scaled_ocr_coordinates_are_masked_at_source_resolution(scale):
    manager = SafeFrameManager(SOURCE, MaskPolicy(padding=0), ocr_scale=scale)
    begin(manager)
    submitted = scan()
    points = [(18, 16), (38, 16), (38, 27), (18, 27)]
    model_page = {"rec_texts": [TEXT], "rec_scores": [0.9],
                  "rec_polys": [[(x * scale, y * scale) for x, y in points]]}
    ocr = OcrEngine(OcrConfig(scale=scale), loader=lambda: lambda _: [model_page])

    assert manager.complete(replace(submitted, result=ocr.scan(submitted.image)))

    output = manager.output()
    assert output.image.shape == submitted.image.shape
    assert not np.any(output.image[16:28, 18:39])
    assert np.all(output.image[15] == 61) and np.all(output.image[28] == 61)


def test_timing_counts_only_approved_updates(manager, monkeypatch):
    timestamps = iter((2.0, 2.010, 5.0, 5.020))
    monkeypatch.setattr("safe_frame.perf_counter", lambda: next(timestamps))
    begin(manager, 1, 1.0)
    assert manager.complete(scan())
    first = manager.output().metrics
    assert first.production_ms == pytest.approx(10) and first.total_ms == pytest.approx(1010)
    assert first.update_ms is None
    begin(manager, 2, 4.0)
    assert manager.output().metrics is first
    assert manager.complete(scan(2))
    second = manager.output().metrics
    assert second.production_ms == pytest.approx(20) and second.total_ms == pytest.approx(1020)
    assert second.update_ms == pytest.approx(3010)


def test_worker_detects_different_id_returned_by_process_and_releases_snapshot(monkeypatch):
    class WrongReply:
        def submit(self, _, frame_id, image, regions):
            future = Future()
            future.set_result((OcrReply(frame_id + 6, OcrResult()), perf_counter()))
            return future

        def shutdown(self, **_):
            pass

    monkeypatch.setattr("ocr_worker.ProcessPoolExecutor", lambda **_: WrongReply())
    worker = OcrWorker(OcrConfig())
    try:
        assert worker.submit(1, perf_counter(), frame())
        result = worker.poll(2, perf_counter())
        assert result.frame_id == 7 and result.result.error == "worker"
        assert worker.image is None
    finally:
        worker.close()
    assert worker.image is worker.future is worker.executor is None


def test_masked_capture_routes_only_manager_output_to_the_preview(monkeypatch):
    class Worker:
        submitted = None

        @property
        def busy(self):
            return self.submitted is not None

        def submit(self, frame_id, captured, image):
            self.submitted = Scan(frame_id, image.copy(), False,
                                  OcrResult((block(TEXT, PRIVATE),), input_sizes=(SOURCE.size,)), None)
            return True

        def poll(self, frame_id, captured):
            if self.submitted is not None and frame_id >= self.submitted.frame_id + 2:
                ready, self.submitted = self.submitted, None
                return ready
            return None

        def close(self):
            self.submitted = None

    monitor = {"width": 120, "height": 90, "left": 0, "top": 0, "unique_id": "display A"}
    desktop = SimpleNamespace(monitors=[{}, monitor], primary_monitor=monitor)
    args = SimpleNamespace(region=None, preview_monitor=None, preview_position=None, ocr_preprocess="original",
                           ocr_scale=1, ocr_padding=48, mask_invalid=False, sensitive_padding=0, frames=5)
    captures = iter([frame(101), frame(202), frame(203), frame(204), frame(205)])
    seen = []
    monkeypatch.setattr(main, "OcrWorker", lambda _: Worker())
    monkeypatch.setattr(main, "current_source", lambda *_: (SOURCE, monitor))
    monkeypatch.setattr(main, "capture_bgr", lambda *_: next(captures))
    monkeypatch.setattr(main, "open_preview", lambda *_, **__: None)
    monkeypatch.setattr(main, "show_masked_preview", lambda output, *_: seen.append(output) or True)
    monkeypatch.setattr(main, "show_preview", lambda *_: pytest.fail("Raw preview was invoked"))
    monkeypatch.setattr(main.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(main, "sleep", lambda _: None)

    main.run_masked_capture(desktop, AppConfig(), args)

    assert [output.frame_id for output in seen] == [None, None, None, 1, 1, 1]
    assert all(not np.any(output.image) for output in seen[:3])
    expected = frame(101)
    expected[16:28, 18:39] = 0
    assert all(output.image is seen[3].image for output in seen[3:])
    np.testing.assert_array_equal(seen[3].image, expected)


def test_warm_cpu_full_job_has_time_to_finish_without_restarting_worker(monkeypatch):
    worker = OcrWorker(OcrConfig())
    worker.model_state = "ready"
    now = 100.0
    monkeypatch.setattr("ocr_worker.perf_counter", lambda: now)
    monkeypatch.setattr(worker, "_dispatch", lambda *_: setattr(worker, "future", Future()))
    assert worker.submit(1, now, frame())
    now += 13
    assert worker.poll(1, now) is None and worker.busy
    now += 18
    assert worker.poll(1, now).result.error == "worker"
    assert not worker.busy
    worker.close()


def test_periodic_gpu_submission_uses_job_time_even_when_capture_is_old(monkeypatch):
    worker = OcrWorker(OcrConfig())
    worker.device = "gpu"
    worker.model_state = "ready"
    now = 100.0
    monkeypatch.setattr("ocr_worker.perf_counter", lambda: now)
    monkeypatch.setattr(worker, "_dispatch", lambda *_: setattr(worker, "future", Future()))
    assert worker.submit(1, now - 31, frame())
    assert worker.last_capture == 69
    now += 0.2
    assert worker.poll(1, now) is None and worker.busy
    worker.future.set_result((OcrReply(1, OcrResult()), now))
    assert worker.poll(1, now).result.error is None
    assert worker.device == "gpu" and not worker.fallback
    worker.close()
