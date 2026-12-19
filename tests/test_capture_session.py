from concurrent.futures import Future
from threading import Event
from time import monotonic, perf_counter, sleep
from types import SimpleNamespace

import numpy as np
import pytest
from mss import ScreenShotError

import capture_session as pipeline
from capture import DxcamCapture, _LINEAR_TO_SRGB, _SRGB_TO_LINEAR, _find_dxgi_output, _linear_dxcam_frame
from config import OcrConfig
from masking import MaskPolicy
from ocr import OcrResult
from ocr_worker import Scan
from regional import Plan, RegionalConfig
from safe_frame import FrameState


def wait_for(condition):
    limit = monotonic() + 3
    while monotonic() < limit:
        value = condition()
        if value:
            return value
        sleep(0.005)
    pytest.fail("Capture session did not reach the expected state")


@pytest.fixture
def live(monkeypatch, request):
    class Worker:
        def __init__(self):
            self.job = None
            self.release = Event()
            self.closed = Event()
            self.submissions = []

        @property
        def busy(self):
            return self.job is not None

        def submit(self, frame_id, captured, image):
            self.submissions.append(frame_id)
            self.job = Scan(frame_id, image.copy(), False, OcrResult(input_sizes=(image.shape[1::-1],)), None)
            return True

        def poll(self, *_):
            if self.job is not None and self.release.is_set():
                self.release.clear()
                ready, self.job = self.job, None
                return ready
            return None

        def close(self):
            self.closed.set()

    closed = []

    class Desktop:
        def close(self):
            closed.append(self)

    def resolve(choice):
        x = 0 if choice.number == 1 else 20
        geometry = {"left": x, "top": 0, "width": 8, "height": 4, "unique_id": choice.monitor_id}
        return geometry, geometry

    worker = Worker()
    grabs = []
    blocked = Event()

    def capture(_desktop, region):
        grabs.append(region["left"])
        return np.full((4, 8, 3), 100 + region["left"], np.uint8)

    monkeypatch.setattr(pipeline, "MSS", Desktop)
    monkeypatch.setattr(pipeline, "OcrWorker", lambda _: worker)
    monkeypatch.setattr(pipeline, "resolve_source", resolve)
    monkeypatch.setattr(pipeline, "capture_bgr", capture)
    monkeypatch.setattr(pipeline, "share_overlaps", lambda *_: blocked.is_set())
    session = pipeline.CaptureSession(100, OcrConfig(), MaskPolicy(), getattr(request, "param", None))
    try:
        yield session, worker, grabs, blocked, closed
    finally:
        session.shutdown()
        session.join()


def test_ocr_startup_failure_reports_error_without_publishing_frame(monkeypatch):
    def fail_start(_config):
        raise OSError("OCR worker startup failure")

    monkeypatch.setattr(pipeline, "OcrWorker", fail_start)
    session = pipeline.CaptureSession(30, OcrConfig(), MaskPolicy())
    session.join()
    assert not session.is_alive()
    view = session.snapshot()
    assert view.status == "failed"
    assert view.last_error == "OCR başlatma"
    assert view.output is None


def test_completed_ocr_wakes_session_without_taking_an_early_capture(live, monkeypatch):
    session, worker, grabs, *_ = live
    submit = worker.submit

    def submitted(*args):
        worker.future = Future()
        return submit(*args)

    monkeypatch.setattr(worker, "submit", submitted)
    session.set_target_fps(1)
    session.configure(pipeline.SourceChoice(1, "A"))
    wait_for(lambda: worker.busy)
    worker.release.set()
    worker.future.set_result(None)
    assert wait_for(lambda: view.output if (view := session.snapshot()).output and view.output.frame_id else None)
    assert len(grabs) == 1


@pytest.mark.parametrize("live", [RegionalConfig()], indirect=True)
def test_coverage_retries_static_scene_and_keeps_last_approval(live, monkeypatch):
    session, worker, _, _, _ = live
    changed = Event()
    complete = pipeline.SafeFrameManager.complete
    failures = 0

    def grab(*_):
        frame = np.full((4, 8, 3), 100, np.uint8)
        if changed.is_set():
            frame[:] = 120
        return frame

    def reject_twice(manager, scan):
        nonlocal failures
        if not changed.is_set() or failures == 2:
            return complete(manager, scan)
        failures += 1
        plan = manager._pending.plan
        manager.fail("Hassas alan kapsamı")
        manager._remember_coverage_retry(scan, plan, (0, 0, 8, 4))
        return False

    monkeypatch.setattr(pipeline, "capture_bgr", grab)
    monkeypatch.setattr(pipeline.SafeFrameManager, "complete", reject_twice)
    # The fixture worker has no context OCR. Keep its results deterministic.
    submit = worker.submit
    monkeypatch.setattr(worker, "submit", lambda ident, ts, image, **_: submit(ident, ts, image))
    session.configure(pipeline.SourceChoice(1, "A"))
    wait_for(lambda: worker.busy)
    worker.release.set()
    wait_for(lambda: (out := session.snapshot().output) and out.frame_id == 1)
    changed.set()
    wait_for(lambda: len(worker.submissions) == 2)
    worker.release.set()
    recovering = wait_for(lambda: view if (view := session.snapshot()).output.failure else None)
    assert recovering.interim is None and recovering.output.published_at is not None
    assert np.all(recovering.output.image == 100)
    wait_for(lambda: len(worker.submissions) == 3)
    worker.release.set()
    wait_for(lambda: len(worker.submissions) == 4)
    assert np.all(session.snapshot().output.image == 100)
    worker.release.set()
    refreshed = wait_for(lambda: out if (out := session.snapshot().output)
                         and out.frame_id == worker.submissions[-1] else None)
    assert np.all(refreshed.image == 120)


def test_thread_source_change_immediately_invalidates_pending_approval(live):
    session, worker, grabs, _, closed = live
    session.configure(pipeline.SourceChoice(1, "A"))
    wait_for(lambda: worker.busy)
    assert wait_for(lambda: session.snapshot().output).frame_id is None
    assert len(worker.submissions) == 1
    session.configure(pipeline.SourceChoice(2, "B"))
    assert session.snapshot().output is None
    worker.release.set()
    wait_for(lambda: 20 in grabs)
    wait_for(lambda: len(worker.submissions) >= 2)
    assert session.snapshot().output.frame_id is None
    worker.release.set()
    output = wait_for(lambda: view.output if (view := session.snapshot()).output and view.output.frame_id else None)
    assert np.all(output.image == 120)
    assert output.frame_id != worker.submissions[0]
    session.shutdown()
    session.join()
    assert worker.closed.is_set() and not session.is_alive() and closed


@pytest.mark.parametrize("live", [RegionalConfig(motion=True)], indirect=True)
def test_coverage_verification_keeps_capture_running_and_discards_result_on_source_change(live, monkeypatch):
    session, worker, grabs, *_ = live
    entered, finish, finished = Event(), Event(), Event()
    original = pipeline.SafeFrameManager.complete
    monkeypatch.setattr(pipeline.SafeFrameManager, "plan", lambda *_: Plan(None, "coverage_scene_check"))
    scene_changed = Event()
    capture = pipeline.capture_bgr

    def grab(desktop, region):
        pixels = capture(desktop, region)
        return pixels + 1 if region["left"] == 0 and scene_changed.is_set() else pixels

    monkeypatch.setattr(pipeline, "capture_bgr", grab)

    def complete(manager, scan):
        if manager.approved is None:
            return original(manager, scan)
        entered.set()
        try:
            assert finish.wait(4)
            return original(manager, scan)
        finally:
            finished.set()

    monkeypatch.setattr(pipeline.SafeFrameManager, "complete", complete)
    session.configure(pipeline.SourceChoice(1, "A"))
    try:
        wait_for(lambda: worker.busy)
        worker.release.set()
        wait_for(lambda: (out := session.snapshot().output) is not None and out.frame_id is not None)
        scene_changed.set()
        wait_for(lambda: len(worker.submissions) >= 2)
        worker.release.set()
        assert entered.wait(3)
        count = len(grabs)
        wait_for(lambda: len(grabs) > count + 2)
        session.configure(pipeline.SourceChoice(2, "B"))
        wait_for(lambda: 20 in grabs)
        finish.set()
        assert finished.wait(3)
        current = session.snapshot().output
        assert current is None or current.frame_id is None
        wait_for(lambda: worker.busy)
        worker.release.set()
        out = wait_for(lambda: o if (o := session.snapshot().output) and o.frame_id is not None else None)
        assert np.all(out.image == 120)
    finally:
        finish.set()


def test_generation_switch_during_poll_never_completes_the_retired_job(live, monkeypatch):
    session, worker, *_ = live
    session.configure(pipeline.SourceChoice(1, "A"))
    wait_for(lambda: worker.busy)
    old_id = worker.submissions[0]
    completed = []
    poll = worker.poll
    complete = pipeline.SafeFrameManager.complete

    def switch_while_polling(*args):
        scan = poll(*args)
        if scan is not None and scan.frame_id == old_id:
            session.configure(pipeline.SourceChoice(2, "B"))
        return scan

    def record(manager, scan):
        completed.append(scan.frame_id)
        return complete(manager, scan)

    monkeypatch.setattr(worker, "poll", switch_while_polling)
    monkeypatch.setattr(pipeline.SafeFrameManager, "complete", record)
    worker.release.set()
    wait_for(lambda: len(worker.submissions) == 2)
    assert not completed
    assert wait_for(lambda: session.snapshot().output).frame_id is None
    worker.release.set()
    wait_for(lambda: (out := session.snapshot().output) and out.frame_id == worker.submissions[1])
    assert completed == [worker.submissions[1]]


def test_pause_keeps_approval_and_panic_rejects_late_ocr_until_explicit_resume(live, monkeypatch):
    session, worker, grabs, *_ = live
    first = pipeline.SourceChoice(1, "A")
    session.configure(first)
    wait_for(lambda: worker.busy)
    worker.release.set()
    old = wait_for(lambda: (out := session.snapshot().output) and out.frame_id and out)
    wait_for(lambda: worker.busy)
    session.suspend()
    assert session.snapshot().output.image is old.image
    worker.release.set()
    wait_for(lambda: not worker.busy)
    before = len(grabs)
    sleep(0.035)
    assert len(grabs) == before
    assert session.snapshot().status == "paused"

    session.resume()
    wait_for(lambda: worker.busy)
    retired = worker.job.frame_id
    original = worker.poll

    def panic_during_poll(*args):
        scan = original(*args)
        if scan is not None and scan.frame_id == retired:
            session.suspend(blackout=True)
            session.configure(pipeline.SourceChoice(2, "B"))
        return scan

    monkeypatch.setattr(worker, "poll", panic_during_poll)
    worker.release.set()
    wait_for(lambda: session.snapshot().status == "panic")
    session.set_motion(True)
    sleep(0.04)
    assert session.snapshot().output is None
    assert 20 not in grabs
    session.resume()
    wait_for(lambda: worker.busy)
    assert worker.job.frame_id > retired
    worker.release.set()
    view = wait_for(lambda: (view := session.snapshot()).output and view.output.frame_id and view)
    assert view.source.monitor == "B"
    assert np.all(view.output.image == 120)


def test_manual_mask_revision_requires_fresh_approval_and_is_bound_to_source(live):
    session, worker, *_ = live
    session.configure(pipeline.SourceChoice(1, "A"))
    wait_for(lambda: worker.busy)
    worker.release.set()
    initial = wait_for(lambda: (v := session.snapshot()).output and v.output.frame_id and v)
    wait_for(lambda: worker.busy)
    retired = worker.job.frame_id
    assert session.set_manual_masks(initial.source, ((1, 0, 3, 2), (5, 2, 2, 2)))
    assert session.snapshot().output is None
    worker.release.set()
    wait_for(lambda: worker.job is not None and worker.job.frame_id > retired)
    assert session.snapshot().output.frame_id is None
    worker.release.set()
    masked = wait_for(lambda: (out := session.snapshot().output) and out.frame_id and out)
    assert not masked.image[:2, 1:4].any() and not masked.image[2:, 5:7].any()
    assert masked.metrics.mask_count == 2 and not masked.image.flags.writeable
    session.configure(pipeline.SourceChoice(2, "B"))
    assert not session.set_manual_masks(initial.source, ())
    if worker.busy:
        worker.release.set()
    wait_for(lambda: (v := session.snapshot()).source and v.source.monitor == "B")
    wait_for(lambda: worker.busy)
    worker.release.set()
    out = wait_for(lambda: (out := session.snapshot().output) and out.frame_id and out)
    assert np.all(out.image == 120)


def test_backend_switch_can_keep_only_the_last_published_approval(live, monkeypatch):
    session, worker, *_ = live
    session.configure(pipeline.SourceChoice(1, "A"))
    wait_for(lambda: worker.busy)
    worker.release.set()
    prior = wait_for(lambda: out if (out := session.snapshot().output) and out.frame_id else None)
    wait_for(lambda: len(worker.submissions) == 2)
    obsolete = worker.submissions[1]
    complete = pipeline.SafeFrameManager.complete

    class Camera:
        def __init__(self, *_):
            self.first = True

        def grab(self):
            if self.first:
                self.first = False
                return np.full((4, 8, 3), 55, np.uint8)
            return None

        def close(self):
            pass

    def switch_before_publication(manager, scan):
        approved = complete(manager, scan)
        if scan.frame_id == obsolete:
            assert approved
            session.set_capture_backend("dxcam")
        return approved

    monkeypatch.setattr(pipeline, "DxcamCapture", Camera)
    monkeypatch.setattr(pipeline.SafeFrameManager, "complete", switch_before_publication)
    worker.release.set()
    wait_for(lambda: len(worker.submissions) == 3)
    assert session.snapshot().output.image is prior.image
    worker.release.set()
    final = wait_for(lambda: out if (out := session.snapshot().output) and out.frame_id == worker.submissions[2] else None)
    assert np.all(final.image == 55)


def test_capture_counts_identical_mss_reads_without_marking_them_distinct(live):
    session, *_ = live
    session.configure(pipeline.SourceChoice(1, "A"))
    wait_for(lambda: session.snapshot().capture_count >= 4)
    assert session.snapshot().distinct_count == 1
    session.configure(pipeline.SourceChoice(2, "B"))
    wait_for(lambda: session.snapshot().capture_count >= 4)
    assert session.snapshot().distinct_count == 1


@pytest.mark.parametrize("live", [RegionalConfig(full_interval=0.08)], indirect=True)
@pytest.mark.parametrize("reject_first_submit", [False, True])
def test_dxcam_still_runs_periodic_full_ocr_when_desktop_is_static(live, monkeypatch, reject_first_submit):
    session, worker, *_ = live
    plan_reasons = []
    original_plan = pipeline.SafeFrameManager.plan

    def record_plan(manager, *args):
        plan = original_plan(manager, *args)
        plan_reasons.append(plan.reason)
        return plan

    monkeypatch.setattr(pipeline.SafeFrameManager, "plan", record_plan)
    if reject_first_submit:
        submit = worker.submit

        def reject_once(*args):
            monkeypatch.setattr(worker, "submit", submit)
            return False

        monkeypatch.setattr(worker, "submit", reject_once)

    class Camera:
        received = False
        last_ticks = 1

        def __init__(self, *_):
            self.first = True

        def matches_cached_monitor(self, _):
            return True

        def grab(self):
            if self.first:
                self.first = False
                return np.full((4, 8, 3), 100, np.uint8)
            return None

        def close(self):
            pass

    monkeypatch.setattr(pipeline, "DxcamCapture", Camera)
    session.set_capture_backend("dxcam")
    session.configure(pipeline.SourceChoice(1, "A"))
    wait_for(lambda: worker.busy)
    worker.release.set()
    first = wait_for(lambda: out if (out := session.snapshot().output) and out.frame_id else None)
    wait_for(lambda: len(worker.submissions) >= 2)
    assert plan_reasons == ["initial"] * (2 if reject_first_submit else 1) + ["periodic"]
    worker.release.set()
    later = wait_for(lambda: out if (out := session.snapshot().output) and out.frame_id != first.frame_id else None)
    assert later.metrics.reason == "periodic"
    assert session.snapshot().capture_backend == "dxcam"


@pytest.mark.parametrize("live", [RegionalConfig()], indirect=True)
def test_rapid_switch_holds_the_last_approval_and_rescans_with_an_empty_cache(live, monkeypatch):
    session, paddle, *_ = live
    rapid = type(paddle)()
    rapid.device, rapid.preparing, rapid.fallback = "gpu", False, False
    monkeypatch.setattr(pipeline, "OcrWorker", lambda config: rapid if config.device == "rapid" else paddle)
    changed = Event()
    monkeypatch.setattr(pipeline, "capture_bgr", lambda *_: np.full((4, 8, 3), 160 if changed.is_set() else 100, np.uint8))
    session.configure(pipeline.SourceChoice(1, "A"))
    wait_for(lambda: paddle.busy)
    paddle.release.set()
    prior = wait_for(lambda: out if (out := session.snapshot().output) and out.frame_id else None)
    changed.set()
    wait_for(lambda: len(paddle.submissions) == 2)
    obsolete = paddle.submissions[-1]

    session.set_ocr_device("rapid")
    wait_for(lambda: rapid.busy)
    paddle.release.set()
    held = session.snapshot().output
    assert paddle.closed.is_set() and held.image is prior.image
    assert rapid.submissions[0] != obsolete
    rapid.release.set()
    published = wait_for(lambda: out if (out := session.snapshot().output) and out.frame_id == rapid.submissions[0] else None)
    assert published.metrics.mode == "full" and published.metrics.reason == "recovery"
    assert session.snapshot().ocr_device == "rapid" and np.all(published.image == 160)


@pytest.mark.parametrize("live", [RegionalConfig()], indirect=True)
def test_rapid_warmup_keeps_the_current_ocr_stream_live(live, monkeypatch):
    session, paddle, *_ = live
    paddle.ready = True
    rapid = type(paddle)()
    rapid.device, rapid.preparing, rapid.ready = "gpu", True, False
    rapid.fallback, rapid.model_state, rapid.loading = False, "preparing", None
    rapid.prepare = lambda: None
    warmed = Event()
    scan = rapid.poll

    def poll(*args):
        if not warmed.is_set():
            return None
        rapid.preparing, rapid.ready, rapid.model_state = False, True, "ready"
        return scan(*args)

    rapid.poll = poll
    monkeypatch.setattr(pipeline, "OcrWorker", lambda config: rapid if config.device == "rapid" else paddle)
    changed = Event()
    monkeypatch.setattr(pipeline, "capture_bgr", lambda *_: np.full((4, 8, 3), 160 if changed.is_set() else 100, np.uint8))
    session.configure(pipeline.SourceChoice(1, "A"))
    wait_for(lambda: paddle.busy)
    paddle.release.set()
    first = wait_for(lambda: out if (out := session.snapshot().output) and out.frame_id else None)

    session.set_ocr_device("rapid")
    wait_for(lambda: session.snapshot().model_state == "switching")
    assert not paddle.closed.is_set()
    previous_jobs = len(paddle.submissions)
    changed.set()
    paddle.release.set()
    wait_for(lambda: len(paddle.submissions) > previous_jobs)
    paddle.release.set()
    updated = wait_for(lambda: out if (out := session.snapshot().output) and out.frame_id != first.frame_id
                       and np.all(out.image == 160) else None)
    assert np.all(updated.image == 160) and session.snapshot().ocr_device == "cpu"

    warmed.set()
    wait_for(lambda: paddle.closed.is_set() and rapid.busy)
    rapid.release.set()
    final = wait_for(lambda: out if (out := session.snapshot().output) and out.frame_id == rapid.submissions[0] else None)
    assert final.metrics.mode == "full" and session.snapshot().ocr_device == "rapid"


@pytest.mark.parametrize("live", [RegionalConfig()], indirect=True)
def test_cancelled_rapid_warmup_keeps_the_current_worker(live, monkeypatch):
    session, paddle, *_ = live
    paddle.ready = True
    rapid = type(paddle)()
    rapid.preparing, rapid.ready = True, False
    rapid.prepare = lambda: None
    monkeypatch.setattr(pipeline, "OcrWorker", lambda config: rapid if config.device == "rapid" else paddle)
    session.configure(pipeline.SourceChoice(1, "A"))
    wait_for(lambda: paddle.busy)
    paddle.release.set()
    wait_for(lambda: out if (out := session.snapshot().output) and out.frame_id else None)

    session.set_ocr_device("rapid")
    wait_for(lambda: session.snapshot().model_state == "switching")
    session.set_ocr_device("cpu")
    wait_for(lambda: rapid.closed.is_set())
    assert not paddle.closed.is_set() and session.snapshot().ocr_device == "cpu"


@pytest.mark.parametrize("live", [RegionalConfig()], indirect=True)
def test_motion_toggle_retires_inflight_work_but_holds_the_last_approved_image(live, monkeypatch):
    session, worker, *_ = live
    changed = Event()
    monkeypatch.setattr(pipeline, "capture_bgr", lambda *_: np.full((4, 8, 3), 160 if changed.is_set() else 100, np.uint8))
    session.configure(pipeline.SourceChoice(1, "A"))
    wait_for(lambda: worker.busy)
    worker.release.set()
    prior = wait_for(lambda: out if (out := session.snapshot().output) and out.frame_id else None)
    changed.set()
    wait_for(lambda: len(worker.submissions) == 2)
    obsolete = worker.submissions[-1]
    session.set_motion(True)
    worker.release.set()
    wait_for(lambda: len(worker.submissions) == 3)
    assert session.snapshot().output.image is prior.image
    worker.release.set()
    published = wait_for(lambda: out if (out := session.snapshot().output) and out.frame_id == worker.submissions[-1] else None)
    assert published.frame_id != obsolete and published.metrics.reason == "recovery"


def test_overlap_pauses_acquisition_and_keeps_last_approved_output(live):
    session, worker, grabs, blocked, _ = live
    session.configure(pipeline.SourceChoice(1, "A"))
    wait_for(lambda: worker.busy)
    worker.release.set()
    approved = wait_for(lambda: view.output if (view := session.snapshot()).output and view.output.frame_id else None)
    blocked.set()
    wait_for(lambda: session.snapshot().status == "blocked")
    grabs_when_blocked = len(grabs)
    sleep(0.13)
    view = session.snapshot()
    assert len(grabs) == grabs_when_blocked
    assert view.capture_fps is None and view.output.image is approved.image
    assert view.output.state == FrameState.FAILED
    worker.release.set()
    blocked.clear()
    wait_for(lambda: len(grabs) > grabs_when_blocked)


def test_capture_failure_keeps_approval_and_last_error_through_recovery(live, monkeypatch):
    session, worker, *_ = live
    session.configure(pipeline.SourceChoice(1, "A"))
    wait_for(lambda: worker.busy)
    worker.release.set()
    approved = wait_for(lambda: view.output if (view := session.snapshot()).output and view.output.frame_id else None)

    def fail(*_):
        raise ScreenShotError("Synthetic failure")

    with monkeypatch.context() as options:
        options.setattr(pipeline, "capture_bgr", fail)
        wait_for(lambda: session.snapshot().status == "capture")
        assert session.snapshot().output.image is approved.image
    wait_for(lambda: session.snapshot().status == "running")
    assert session.snapshot().last_error == "yakalama"


def test_invalid_monitor_discards_approval_and_inflight_result(live, monkeypatch):
    session, worker, *_ = live
    session.configure(pipeline.SourceChoice(1, "A"))
    wait_for(lambda: worker.busy)
    worker.release.set()
    wait_for(lambda: view.output if (view := session.snapshot()).output and view.output.frame_id else None)
    wait_for(lambda: worker.busy)

    def unavailable(_choice):
        raise ValueError("Synthetic unavailable monitor")

    monkeypatch.setattr(pipeline, "resolve_source", unavailable)
    wait_for(lambda: session.snapshot().status == "source")
    worker.release.set()
    wait_for(lambda: not worker.busy)
    output = session.snapshot().output
    assert output.frame_id is None and not np.any(output.image)
    assert session.snapshot().last_error == "kaynak"


@pytest.mark.parametrize("live", [RegionalConfig(enabled=False)], indirect=True)
def test_ocr_mode_change_rejects_pending_full_job_and_uses_new_cache(live):
    session, worker, *_ = live
    session.configure(pipeline.SourceChoice(1, "A"))
    wait_for(lambda: worker.busy)
    obsolete = worker.submissions[-1]
    session.set_regional(True)
    assert session.snapshot().output is None
    worker.release.set()
    wait_for(lambda: len(worker.submissions) == 2)
    assert session.snapshot().output.frame_id is None
    worker.release.set()
    approved = wait_for(lambda: view.output if (view := session.snapshot()).output and view.output.frame_id else None)
    assert approved.frame_id != obsolete and approved.metrics.reason == "initial"
    sleep(0.15)
    assert len(worker.submissions) == 2 and session.snapshot().output.image is approved.image


def test_dxgi_matches_desktop_handle_and_bounds_across_adapters():
    def output(handle, left, attached=True):
        rect = SimpleNamespace(left=left, top=0, right=left + 1920, bottom=1080)
        return SimpleNamespace(hmonitor=handle, attached_to_desktop=attached,
                               desc=SimpleNamespace(DesktopCoordinates=rect))

    primary = output(10, 0)
    clone = output(33, -1920)
    secondary = output(20, -1920)
    candidates = [(0, primary), (0, clone), (1, output(20, -1920, False)), (2, secondary)]
    bounds = (-1920, 0, 0, 1080)
    assert _find_dxgi_output(candidates, bounds, 20) == (2, secondary)
    with pytest.raises(RuntimeError):
        _find_dxgi_output(candidates, bounds, 10)
    with pytest.raises(RuntimeError):
        _find_dxgi_output([*candidates, (4, secondary)], bounds, 20)


def test_dxcam_filters_both_reused_timestamps_and_equal_roi_pixels():
    reader = DxcamCapture.__new__(DxcamCapture)
    reader.bounds = (0, 0, 8, 4)
    reader.handle = 1
    reader.shape = (4, 8, 3)
    reader.last_frame, reader.last_ticks = None, 0
    reader._linear_color = False
    reader.opened_at = perf_counter()
    rect = SimpleNamespace(left=0, top=0, right=8, bottom=4)
    reader.output = SimpleNamespace(hmonitor=1, attached_to_desktop=True, update_desc=lambda: None,
                                    desc=SimpleNamespace(DesktopCoordinates=rect))
    frames = iter([(4, 0), (5, 111), (5, 225), (6, 111), (7, 122)])
    duplicated = SimpleNamespace(latest_frame_ticks=0)
    reused = np.empty(reader.shape, np.uint8)

    def grab(*, copy, new_frame_only):
        assert new_frame_only
        duplicated.latest_frame_ticks, pixel = next(frames)
        reused.fill(pixel)
        return reused.copy() if copy else reused

    reader.camera = SimpleNamespace(grab=grab, _duplicator=duplicated)
    assert reader.grab() is None and reader.last_frame is None
    first = reader.grab()
    assert np.all(first == 111) and not np.shares_memory(first, reused)
    assert reader.grab() is None and reader.grab() is None
    assert np.all(reader.grab() == 122)
    assert np.all(first == 111)
    rect.left = 1
    with pytest.raises(RuntimeError, match="DXGI çıkışı"):
        reader.grab()


def test_dxcam_color_calibration_only_corrects_measured_linear_frames():
    levels = np.tile(np.arange(256, dtype=np.uint8), (512, 2))
    reference = np.repeat(levels[:, :, None], 3, axis=2)
    linear = _SRGB_TO_LINEAR[reference]
    assert _linear_dxcam_frame(linear, reference) is True
    assert _linear_dxcam_frame(reference, reference) is False
    assert _linear_dxcam_frame(np.roll(reference, 47, axis=1), reference) is None
    restored = _LINEAR_TO_SRGB[linear].astype(np.int16)
    assert np.max(np.abs(restored - reference.astype(np.int16))) <= 7


def test_dxcam_initial_black_frame_times_out_instead_of_being_approved():
    reader = DxcamCapture.__new__(DxcamCapture)
    reader.bounds, reader.handle, reader.shape = (0, 0, 8, 4), 1, (4, 8, 3)
    reader.last_frame, reader.last_ticks, reader.received = None, 0, False
    reader.opened_at = perf_counter() - 4
    rect = SimpleNamespace(left=0, top=0, right=8, bottom=4)
    reader.output = SimpleNamespace(hmonitor=1, attached_to_desktop=True, update_desc=lambda: None,
                                    desc=SimpleNamespace(DesktopCoordinates=rect))
    reader.camera = SimpleNamespace(grab=lambda **_: np.zeros(reader.shape, np.uint8),
                                    _duplicator=SimpleNamespace(latest_frame_ticks=1))
    with pytest.raises(RuntimeError, match="ilk kareyi sağlayamadı"):
        reader.grab()
    assert reader.last_frame is None and not reader.received


@pytest.mark.parametrize("transition", ["access_loss", "switch"])
def test_dxcam_transition_never_approves_an_inflight_frame(live, monkeypatch, transition):
    session, worker, grabs, _, _ = live
    second, lost = Event(), Event()
    cameras = []

    class Camera:
        def __init__(self, *_):
            cameras.append(self)
            self.index = 0
            self.closed = False

        def grab(self):
            if lost.is_set():
                raise RuntimeError("Synthetic DXGI access loss")
            if self.index == 0 or (self.index == 1 and second.is_set()):
                self.index += 1
                return np.full((4, 8, 3), 40 * self.index, np.uint8)
            return None

        def close(self):
            self.closed = True

    monkeypatch.setattr(pipeline, "DxcamCapture", Camera)
    session.set_capture_backend("dxcam")
    session.configure(pipeline.SourceChoice(1, "A"))
    wait_for(lambda: worker.busy)
    assert session.snapshot().output.frame_id is None
    worker.release.set()
    prior = wait_for(lambda: view.output if (view := session.snapshot()).output and view.output.frame_id else None)
    assert np.all(prior.image == 40)
    # Static/no-update buffers do not enqueue OCR or change the approved timestamp, even in full mode.
    sleep(0.1)
    assert len(worker.submissions) == 1 and session.snapshot().output.image is prior.image
    second.set()
    wait_for(lambda: len(worker.submissions) == 2)
    obsolete = worker.submissions[-1]
    if transition == "access_loss":
        lost.set()
        wait_for(lambda: session.snapshot().capture_fallback)
        assert session.snapshot().output.image is prior.image
    else:
        session.set_capture_backend("mss")
        assert session.snapshot().output.image is prior.image
        assert session.snapshot().output.pending_id is None
    wait_for(lambda: len(grabs) > 0)
    assert len(cameras) == 1 and cameras[0].closed
    worker.release.set()
    wait_for(lambda: len(worker.submissions) == 3)
    held = session.snapshot().output
    assert held.frame_id != obsolete
    assert held.image is prior.image
    worker.release.set()
    approved = wait_for(lambda: view.output if (view := session.snapshot()).output and
                        view.output.frame_id == worker.submissions[2] else None)
    assert np.all(approved.image == 100) and session.snapshot().capture_backend == "mss"


@pytest.mark.parametrize("backend", ["dxcam", "auto"])
def test_dxcam_unavailable_starts_with_black_then_approves_mss(live, monkeypatch, backend):
    session, worker, grabs, _, _ = live

    def unavailable(*_):
        raise ImportError("Synthetic missing DXcam dependency")

    monkeypatch.setattr(pipeline, "DxcamCapture", unavailable)
    session.set_capture_backend(backend)
    session.configure(pipeline.SourceChoice(1, "A"))
    wait_for(lambda: session.snapshot().capture_fallback and worker.busy)
    start = session.snapshot().output
    assert start.frame_id is None and not np.any(start.image) and grabs
    worker.release.set()
    approved = wait_for(lambda: view.output if (view := session.snapshot()).output and view.output.frame_id else None)
    assert np.all(approved.image == 100)


def test_window_source_rehearsal_and_loss_are_isolated_from_desktop(live, monkeypatch):
    session, worker, desktop_grabs, overlap, _ = live
    closed = Event()
    next_value = 130

    class Window:
        size = (8, 4)

        def grab(self, size):
            assert size == self.size
            return np.full((size[1], size[0], 3), next_value, np.uint8), pipeline.perf_counter()

        def finished(self):
            return closed.is_set()

        def close(self):
            pass

    capture = Window()
    capture.closed = closed
    target = pipeline.WindowTarget(300, 10, 5)
    monkeypatch.setattr(pipeline, "window_state", lambda _: None)
    monkeypatch.setattr(pipeline, "WindowCapture", lambda selected: capture if selected is target else None)
    overlap.set()
    session.set_share_window(44)
    session.configure(pipeline.SourceChoice(0, None, window=target))
    wait_for(lambda: worker.busy)
    worker.release.set()
    first = wait_for(lambda: view.output if (view := session.snapshot()).output and view.output.frame_id else None)
    assert np.all(first.image == 130) and not desktop_grabs
    assert session.snapshot().source.window
    assert session.arm_rehearsal()

    next_value = 190
    def publication():
        worker.release.set()
        sample = session.rehearsal()
        return sample if sample and sample.publication_ms is not None else None

    ready = wait_for(publication)
    assert ready.publication_ms >= ready.capture_ms >= 0
    assert np.all(session.snapshot().output.image == 190)

    source = session.snapshot().source
    assert session.set_manual_masks(source, ((0, 0, 4, 4),))
    capture.size = (16, 8)
    wait_for(lambda: session.snapshot().status == "window_resize_mask")
    assert session.snapshot().output is None and session.snapshot().source == source
    capture.size = (8, 4)
    def restored():
        worker.release.set()
        view = session.snapshot()
        return view.output if view.output and view.output.frame_id is not None else None

    restored_output = wait_for(restored)
    assert np.all(restored_output.image[:, :4] == 0)

    session.suspend()
    closed.set()
    # A paused capture has already released its WGC session. The window owner check still applies.
    monkeypatch.setattr(pipeline, "window_state", lambda _: "window_lost")
    wait_for(lambda: session.snapshot().status == "window_lost")
    assert session.snapshot().output is None and not desktop_grabs


@pytest.mark.parametrize("live", [RegionalConfig(full_interval=30, max_area=.01)], indirect=True)
def test_mss_change_burst_submits_latest_pixels_once_without_repeating_static_frame(live, monkeypatch):
    session, worker, *_ = live
    pixel = 100

    def grab(*_):
        return np.full((4, 8, 3), pixel, np.uint8)

    monkeypatch.setattr(pipeline, "capture_bgr", grab)
    session.configure(pipeline.SourceChoice(1, "A"))
    wait_for(lambda: worker.busy)
    pixel = 140
    wait_for(lambda: session.snapshot().distinct_count == 2)
    pixel = 180
    wait_for(lambda: session.snapshot().distinct_count == 3)
    worker.release.set()
    wait_for(lambda: len(worker.submissions) == 2)
    assert np.all(worker.job.image == 180)
    worker.release.set()
    wait_for(lambda: (view := session.snapshot()).output and view.output.frame_id == worker.submissions[-1])
    mark = session.snapshot().capture_count
    wait_for(lambda: session.snapshot().capture_count >= mark + 6)
    assert len(worker.submissions) == 2


def test_live_profile_change_hides_old_approval_and_retires_inflight_scan(live):
    session, worker, *_ = live
    session.configure(pipeline.SourceChoice(1, "A"))
    wait_for(lambda: worker.busy)
    worker.release.set()
    old = wait_for(lambda: out if (out := session.snapshot().output) and out.frame_id else None)
    wait_for(lambda: len(worker.submissions) >= 2)
    obsolete = worker.submissions[-1]

    # Identical coverage options still require a newly approved profile frame.
    session.apply_profile("mss", "cpu", False, False, False, True, frozenset(pipeline.Category),
                          padding=MaskPolicy().padding, include_invalid=False, fps=100)
    assert not (session.snapshot().output and session.snapshot().output.frame_id)
    worker.release.set()
    wait_for(lambda: worker.submissions[-1] > obsolete)
    assert not (session.snapshot().output and session.snapshot().output.frame_id)
    worker.release.set()
    current = wait_for(lambda: out if (out := session.snapshot().output) and out.frame_id else None)
    assert current.frame_id > obsolete and current.frame_id != old.frame_id


def _make_interim_output(manager, captured_at, fill=77):
    pixels = np.full_like(manager.approved.image, fill)
    pixels.setflags(write=False)
    return pipeline.SafeOutput(pixels, manager.state, manager.approved.frame_id,
                               captured_at=captured_at, published_at=perf_counter())


@pytest.mark.parametrize("live", [RegionalConfig(enabled=True, motion=True)], indirect=True)
def test_slow_interim_keeps_capture_and_ocr_running_and_publishes_approval_immediately(live, monkeypatch):
    session, worker, grabs, *_ = live
    pixel = 100
    first_entered, first_release, first_done = Event(), Event(), Event()
    composed_pixels = []

    def grab(_desktop, region):
        grabs.append(region["left"])
        return np.full((4, 8, 3), pixel, np.uint8)

    def slow_interim(manager, image, captured_at, plan):
        val = int(image[0, 0, 0])
        composed_pixels.append(val)
        if len(composed_pixels) == 1:
            first_entered.set()
            try:
                assert first_release.wait(4)
                return _make_interim_output(manager, captured_at, fill=val)
            finally:
                first_done.set()
        return _make_interim_output(manager, captured_at, fill=val)

    monkeypatch.setattr(pipeline, "capture_bgr", grab)
    monkeypatch.setattr(pipeline.SafeFrameManager, "interim_output", slow_interim)

    session.configure(pipeline.SourceChoice(1, "A"))
    try:
        wait_for(lambda: worker.busy)
        worker.release.set()
        first = wait_for(lambda: out if (out := session.snapshot().output) and out.frame_id else None)

        # Trigger interim composition on pixel=110 and block inside interim_output.
        pixel = 110
        assert first_entered.wait(3)
        grabs_at_block = len(grabs)

        # While interim_output is blocked, capture continues and only the latest pending input is kept.
        for next_val in (120, 130, 140, 150):
            pixel = next_val
            wait_for(lambda target=len(grabs) + 1: len(grabs) >= target)
        assert len(grabs) >= grabs_at_block + 4

        # OCR also continues and publishes the new full approval immediately without waiting for interim_output.
        wait_for(lambda: len(worker.submissions) >= 2 and worker.busy)
        worker.release.set()
        approved = wait_for(lambda: out if (out := session.snapshot().output)
                            and out.frame_id != first.frame_id else None)
        assert not first_release.is_set()
        assert approved.frame_id > first.frame_id
        assert session.snapshot().interim is None

        # Releasing the old-base interim (110) must drop its stale result; only the latest
        # pending frame (150) is composed against the new approval, skipping 120/130/140.
        first_release.set()
        assert first_done.wait(3)
        fresh = wait_for(lambda: session.snapshot().interim)
        view = session.snapshot()
        assert view.output.frame_id == approved.frame_id
        assert fresh.frame_id == approved.frame_id
        assert int(fresh.image[0, 0, 0]) == 150
        assert composed_pixels == [110, 150]
    finally:
        first_release.set()


@pytest.mark.parametrize("live", [RegionalConfig(enabled=True, motion=True)], indirect=True)
def test_async_interim_bounded_mailbox_avoids_starvation_and_never_regresses(live, monkeypatch):
    session, worker, grabs, *_ = live
    frame_val = [100]
    published_interims = []
    orig_on_publish = session._on_publish

    def record_publish(view):
        if view.interim is not None:
            published_interims.append((view.interim.captured_at, int(view.interim.image[0, 0, 0])))
        if orig_on_publish:
            orig_on_publish(view)

    session._on_publish = record_publish
    active_count = [0]
    max_active = [0]
    started_vals = []

    def grab(_desktop, region):
        grabs.append(region["left"])
        if frame_val[0] < 220 and session.snapshot().output and session.snapshot().output.frame_id:
            frame_val[0] += 1
        return np.full((4, 8, 3), frame_val[0], np.uint8)

    def paced_interim(manager, image, captured_at, plan):
        active_count[0] += 1
        max_active[0] = max(max_active[0], active_count[0])
        val = int(image[0, 0, 0])
        started_vals.append(val)
        try:
            # Slower than the 10ms capture period: must not starve interim output.
            sleep(0.025)
            return _make_interim_output(manager, captured_at, fill=val)
        finally:
            active_count[0] -= 1

    monkeypatch.setattr(pipeline, "capture_bgr", grab)
    monkeypatch.setattr(pipeline.SafeFrameManager, "interim_output", paced_interim)

    session.configure(pipeline.SourceChoice(1, "A"))
    wait_for(lambda: worker.busy)
    worker.release.set()
    wait_for(lambda: (out := session.snapshot().output) and out.frame_id)

    # Keep OCR blocked while frames advance rapidly; interim must still progress smoothly.
    wait_for(lambda: len({v for _, v in published_interims}) >= 3)
    assert max_active[0] == 1
    assert len(started_vals) < frame_val[0] - 100 + 2  # Intermediate frames collapsed in 1-slot pending mailbox.
    times = [ts for ts, _ in published_interims]
    vals = [v for _, v in published_interims]
    assert times == sorted(times)
    assert vals == sorted(vals)


@pytest.mark.parametrize("live", [RegionalConfig(enabled=True, motion=True)], indirect=True)
def test_async_interim_drops_overly_stale_result_when_newer_frames_exist(live, monkeypatch):
    session, worker, grabs, *_ = live
    monkeypatch.setattr(pipeline, "INTERIM_MAX_LAG_S", 0.04)
    val = [100]
    entered, release = Event(), Event()
    calls = [0]

    def grab(_desktop, region):
        grabs.append(region["left"])
        if calls[0] >= 1 and val[0] < 160:
            val[0] += 1
        return np.full((4, 8, 3), val[0], np.uint8)

    def delayed_first(manager, image, captured_at, plan):
        calls[0] += 1
        pixel = int(image[0, 0, 0])
        if calls[0] == 1:
            entered.set()
            assert release.wait(4)
            return _make_interim_output(manager, captured_at, fill=pixel)
        return _make_interim_output(manager, captured_at, fill=pixel)

    monkeypatch.setattr(pipeline, "capture_bgr", grab)
    monkeypatch.setattr(pipeline.SafeFrameManager, "interim_output", delayed_first)

    session.configure(pipeline.SourceChoice(1, "A"))
    try:
        wait_for(lambda: worker.busy)
        worker.release.set()
        wait_for(lambda: (out := session.snapshot().output) and out.frame_id)
        val[0] = 105
        assert entered.wait(3)
        # Let newer frames advance well past INTERIM_MAX_LAG_S (0.04s).
        sleep(0.12)
        assert val[0] > 108
        release.set()
        # First stale result (105) must be dropped, while a fresh newer frame is published.
        fresh = wait_for(lambda: session.snapshot().interim)
        assert int(fresh.image[0, 0, 0]) > 105
    finally:
        release.set()


@pytest.mark.parametrize("live", [RegionalConfig(enabled=True, motion=True)], indirect=True)
def test_same_latest_is_not_recomposed_after_new_approval(live, monkeypatch):
    session, worker, grabs, *_ = live
    pixel = [100]
    composed = []

    def grab(_desktop, region):
        grabs.append(region["left"])
        return np.full((4, 8, 3), pixel[0], np.uint8)

    def record_interim(manager, image, captured_at, plan):
        val = int(image[0, 0, 0])
        composed.append((manager.approved.frame_id, val))
        return _make_interim_output(manager, captured_at, fill=val)

    monkeypatch.setattr(pipeline, "capture_bgr", grab)
    monkeypatch.setattr(pipeline.SafeFrameManager, "interim_output", record_interim)

    session.configure(pipeline.SourceChoice(1, "A"))
    wait_for(lambda: worker.busy)
    worker.release.set()
    first = wait_for(lambda: out if (out := session.snapshot().output) and out.frame_id else None)

    # Frame 110 goes to OCR (held), then frame 120 becomes latest and gets composed once under first.frame_id.
    pixel[0] = 110
    wait_for(lambda: len(worker.submissions) >= 2 and worker.busy)
    pixel[0] = 120
    wait_for(lambda: (it := session.snapshot().interim) is not None and int(it.image[0, 0, 0]) == 120)
    count_for_120 = sum(1 for _, v in composed if v == 120)
    assert count_for_120 == 1

    # Approve frame 110 while latest stays 120: must publish approval immediately and NOT recompose 120.
    worker.release.set()
    second = wait_for(lambda: out if (out := session.snapshot().output) and out.frame_id != first.frame_id else None)
    assert second.frame_id > first.frame_id
    mark = len(grabs)
    wait_for(lambda: len(grabs) >= mark + 5)
    assert sum(1 for _, v in composed if v == 120) == 1


@pytest.mark.parametrize("live", [RegionalConfig(enabled=True, motion=True)], indirect=True)
@pytest.mark.parametrize("trigger", ["source_switch", "pause", "panic", "policy", "motion_off", "backend", "resize", "failure"])
def test_stale_interim_rejected_across_invalidations(live, monkeypatch, trigger):
    session, worker, grabs, *_ = live
    pixel = [100]
    size = [8, 4]
    fail_capture = Event()
    entered, release, done = Event(), Event(), Event()

    def resolve(choice):
        x = 0 if choice.number == 1 else 20
        geometry = {"left": x, "top": 0, "width": size[0], "height": size[1], "unique_id": choice.monitor_id}
        return geometry, geometry

    def grab(_desktop, region):
        grabs.append(region["left"])
        if fail_capture.is_set():
            raise ScreenShotError("Synthetic capture failure")
        return np.full((region["height"], region["width"], 3), pixel[0], np.uint8)

    def blocking_interim(manager, image, captured_at, plan):
        entered.set()
        try:
            assert release.wait(4)
            return _make_interim_output(manager, captured_at, fill=211)
        finally:
            done.set()

    monkeypatch.setattr(pipeline, "resolve_source", resolve)
    monkeypatch.setattr(pipeline, "capture_bgr", grab)
    monkeypatch.setattr(pipeline.SafeFrameManager, "interim_output", blocking_interim)

    session.configure(pipeline.SourceChoice(1, "A"))
    try:
        wait_for(lambda: worker.busy)
        worker.release.set()
        wait_for(lambda: (out := session.snapshot().output) and out.frame_id)

        pixel[0] = 135
        assert entered.wait(3)

        if trigger == "source_switch":
            session.configure(pipeline.SourceChoice(2, "B"))
        elif trigger == "pause":
            session.suspend(blackout=False)
        elif trigger == "panic":
            session.suspend(blackout=True)
        elif trigger == "policy":
            session.set_mask_options(padding=6, include_invalid=True)
        elif trigger == "motion_off":
            session.set_motion(False)
        elif trigger == "backend":
            def unavailable(*_args, **_kwargs):
                raise ImportError("Synthetic DXcam stub; this test covers interim invalidation, not real DXGI")

            monkeypatch.setattr(pipeline, "DxcamCapture", unavailable)
            session.set_capture_backend("dxcam")
        elif trigger == "resize":
            size[0], size[1] = 12, 6
            wait_for(lambda: session.snapshot().source and session.snapshot().source.size == (12, 6))
        elif trigger == "failure":
            fail_capture.set()
            wait_for(lambda: session.snapshot().status == "capture")

        assert session.snapshot().interim is None
        release.set()
        assert done.wait(3)
        sleep(0.05)
        view = session.snapshot()
        assert view.interim is None
        if trigger == "panic":
            assert view.output is None
    finally:
        release.set()


@pytest.mark.parametrize("live", [RegionalConfig(enabled=True, motion=True)], indirect=True)
def test_interim_preserves_masks_and_never_exposes_raw_pixels(live, monkeypatch):
    from regional import region_view, translate
    from sensitive_eval import block

    session, worker, grabs, *_ = live
    width, height = 320, 240
    rng = np.random.default_rng(7)
    base = np.full((height, width, 3), 235, np.uint8)
    for y in range(24, height - 24, 32):
        base[y:y + 18, 24:width - 24] = rng.integers(30, 190, (18, width - 48, 3), dtype=np.uint8)
    iban_box = (30, 56, 200, 18)
    other_box = (30, 120, 160, 18)
    texts = (
        block("TR12 0000 00A1 2B34 56CD E789 01", iban_box),
        block("Genel bilgi satiri", other_box),
    )

    shift = (0, 20)
    scrolled = np.full_like(base, 210)
    scrolled[20:, :] = base[:-20, :]
    scrolled[:20, :] = (217, 19, 231)  # New unapproved raw pixels entering at top.

    phase = [0]

    def resolve(choice):
        geometry = {"left": 0, "top": 0, "width": width, "height": height, "unique_id": choice.monitor_id}
        return geometry, geometry

    def grab(_desktop, region):
        grabs.append(region["left"])
        return (base if phase[0] == 0 else scrolled).copy()

    def submit_with_iban(frame_id, captured, image, regions=None, **_kwargs):
        worker.submissions.append(frame_id)
        expected = tuple(regions) if regions is not None else ((0, 0, width, height),)
        sizes = tuple((w, h) for _, _, w, h in expected)
        result = OcrResult(texts=texts if regions is None else (), input_sizes=sizes, regions=regions)
        worker.job = Scan(frame_id, image.copy(), regions is not None, result, None, owns_image=True)
        return True

    monkeypatch.setattr(pipeline, "resolve_source", resolve)
    monkeypatch.setattr(pipeline, "capture_bgr", grab)
    monkeypatch.setattr(worker, "submit", submit_with_iban)

    session.configure(pipeline.SourceChoice(1, "A"))
    wait_for(lambda: worker.busy)
    worker.release.set()
    approved = wait_for(lambda: out if (out := session.snapshot().output) and out.frame_id else None)
    # Approved frame must mask the IBAN box.
    assert not region_view(approved.image, iban_box).any()

    # The new strip keeps approved pixels until OCR finishes.
    phase[0] = 1
    interim = wait_for(lambda: session.snapshot().interim)
    assert interim.frame_id == approved.frame_id
    assert not interim.image.flags.writeable
    np.testing.assert_array_equal(interim.image[:20], approved.image[:20])
    assert not region_view(interim.image, translate(iban_box, shift)).any()
    assert not np.shares_memory(interim.image, scrolled)

    # Defense-in-depth: even if scroll_preview were tricked into returning raw pixels, it is rejected.
    monkeypatch.setattr(pipeline.SafeFrameManager, "interim_output",
                        lambda mgr, image, ts, _p: pipeline.SafeOutput(
                            image, mgr.state, mgr.approved.frame_id, captured_at=ts, published_at=perf_counter()))
    phase[0] = 0
    # Feed a fresh pixel mutation so a new interim job runs with the raw-returning mock.
    base_mutated = base.copy()
    base_mutated[0, 0] = (1, 2, 3)
    scrolled_mutated = scrolled.copy()
    scrolled_mutated[20, 0] = (4, 5, 6)
    monkeypatch.setattr(pipeline, "capture_bgr", lambda *_: scrolled_mutated.copy())
    prev_interim = interim
    sleep(0.08)
    current_interim = session.snapshot().interim
    # Raw-returning interim must never replace the safe interim.
    assert current_interim is prev_interim or current_interim is None
