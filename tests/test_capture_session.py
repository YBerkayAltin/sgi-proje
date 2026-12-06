from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace

import numpy as np
import pytest
from mss import ScreenShotError

import capture_session as pipeline
from capture import DxcamCapture, _find_dxgi_output
from config import OcrConfig
from masking import MaskPolicy
from ocr import OcrResult
from ocr_worker import Scan
from regional import RegionalConfig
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
    reader.opened_at = monotonic()
    rect = SimpleNamespace(left=0, top=0, right=8, bottom=4)
    reader.output = SimpleNamespace(hmonitor=1, attached_to_desktop=True, update_desc=lambda: None,
                                    desc=SimpleNamespace(DesktopCoordinates=rect))
    frames = iter([(5, 111), (5, 225), (6, 111), (7, 122)])
    duplicated = SimpleNamespace(latest_frame_ticks=0)
    reused = np.empty(reader.shape, np.uint8)

    def grab(*, copy, new_frame_only):
        assert new_frame_only
        duplicated.latest_frame_ticks, pixel = next(frames)
        reused.fill(pixel)
        return reused.copy() if copy else reused

    reader.camera = SimpleNamespace(grab=grab, _duplicator=duplicated)
    first = reader.grab()
    assert np.all(first == 111) and not np.shares_memory(first, reused)
    assert reader.grab() is None and reader.grab() is None
    assert np.all(reader.grab() == 122)
    assert np.all(first == 111)
    rect.left = 1
    with pytest.raises(RuntimeError, match="DXGI çıkışı"):
        reader.grab()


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
