from dataclasses import replace
from threading import Event
from time import monotonic, perf_counter, sleep

import cv2
import numpy as np
import pytest

from config import OcrConfig
import capture_session as pipeline
from masking import MaskPolicy
from ocr import OcrEngine, OcrResult
from ocr_worker import Scan
from regional import Plan, RegionalConfig, choose_regions, contains, pixel_changes
from safe_frame import CaptureSource, FrameState, SafeFrameManager
from sensitive_eval import block


SIZE = (340, 240)
SOURCE = CaptureSource("display", (0, 0, *SIZE), (0, 0, *SIZE))
CONFIG = RegionalConfig(context=8, full_interval=10, max_regions=3, max_area=0.4, kernel=3)


def frame():
    return np.full((SIZE[1], SIZE[0], 3), 190, np.uint8)


def submit(manager, frame_id, image, texts=(), *, plan=None, error=None, reported=None, returned_id=None, visual=None):
    plan = manager.plan(image) if plan is None else plan
    assert manager.queue(frame_id, perf_counter(), plan=plan, captured_done_at=perf_counter())
    assert manager.begin(frame_id)
    regions = plan.regions or ((0, 0, *SIZE),)
    dimensions = tuple((w, h) for _, _, w, h in regions)
    scan = Scan(frame_id if returned_id is None else returned_id, image, plan.regions is not None,
                OcrResult(texts, input_sizes=dimensions, error=error, regions=regions if reported is None else reported),
                26.0, perf_counter(), perf_counter(), visual)
    return manager.complete(scan)


@pytest.fixture
def manager():
    return SafeFrameManager(SOURCE, MaskPolicy(padding=0), regional=CONFIG)


def test_initial_full_and_identical_frames_do_not_produce_new_approvals(manager):
    start = frame()
    assert manager.plan(start).reason == "initial"
    assert submit(manager, 1, start)
    snapshot = manager.output()
    for next_id in range(2, 10):
        plan = manager.plan(start.copy())
        assert plan.regions == () and plan.reason == "unchanged"
        assert not manager.queue(next_id, perf_counter(), plan=plan)
        assert manager.output().image is snapshot.image
        assert manager.output().published_at == snapshot.published_at


def test_nearby_changes_merge_context_and_distant_changes_stay_separate():
    before = frame()
    changed = before.copy()
    changed[20:22, 20:23] += 1
    changed[20:22, 27:29] -= 1
    changed[100:101, 240:241, 0] += 1
    plan = choose_regions(pixel_changes(before, changed), (), CONFIG)
    assert len(plan.regions) == 2
    assert contains(plan.regions[0], (12, 12, 25, 18))
    assert contains(plan.regions[1], (232, 92, 17, 17))


def test_exact_pixels_distinguish_colors_with_identical_grayscale():
    before = frame()
    after = before.copy()
    before[50, 60] = (10, 10, 10)
    after[50, 60] = (11, 10, 10)
    assert np.array_equal(cv2.cvtColor(before, cv2.COLOR_BGR2GRAY), cv2.cvtColor(after, cv2.COLOR_BGR2GRAY))
    decision = choose_regions(pixel_changes(before, after), (), CONFIG)
    assert decision.reason == "regional" and contains(decision.regions[0], (60, 50, 1, 1))


def test_fragmented_video_keeps_context_and_whole_text_in_one_crop():
    changes = np.zeros((240, 340), np.uint8)
    changes[50:140:10, 50:140:10] = 255
    label = block("example", (130, 56, 48, 18))
    plan = choose_regions(changes.copy(), (label,), CONFIG)
    assert plan.reason == "regional"
    region, = plan.regions
    assert contains(region, (41, 41, 99, 99))
    assert contains(region, label.bounds)
    changes[220, 320] = 255
    assert choose_regions(changes, (label,), CONFIG).regions is None


@pytest.mark.parametrize("reason", ["many", "large"])
def test_fragmentation_or_area_falls_back_to_full(reason):
    before, changed = frame(), frame()
    if reason == "many":
        for x in (10, 80, 150, 220):
            changed[12:13, x:x + 1] = 1
    else:
        changed[:140] = 1
    decision = choose_regions(pixel_changes(before, changed), (), CONFIG)
    assert decision.regions is None and decision.reason == reason


def test_old_mask_outside_crop_is_kept_and_current_result_replaces_changed_text(manager):
    start = frame()
    old = block("Parola: StageSixDemo-1!", (38, 32, 130, 16))
    distant = block("Parola: AlwaysMask-2!", (40, 174, 130, 16))
    start[42:44, 145:150] = 150
    assert submit(manager, 1, start, (old, distant))
    changed = start.copy()
    changed[42:44, 145:150] = 190
    plan = manager.plan(changed)
    assert len(plan.regions) == 1 and contains(plan.regions[0], old.bounds)
    assert submit(manager, 2, changed, (), plan=plan)  # the first password was removed
    output = manager.output()
    assert output.metrics.mode == "regional"
    assert np.all(output.image[32:48, 38:168] == changed[32:48, 38:168])
    assert not np.any(output.image[174:190, 40:170])


def test_regional_masking_only_writes_the_owned_merge_buffer(manager):
    image = frame()
    hit = block("Parola: StageNineDemo!", (38, 32, 128, 18))
    assert submit(manager, 1, image, (hit,))
    previous = manager.output().image
    before = previous.copy()
    changed = image.copy()
    changed[38, 100] = 201
    original = changed.copy()
    assert submit(manager, 2, changed, (hit,))
    current = manager.output().image
    assert manager.output().metrics.mode == "regional" and not current.flags.writeable
    assert not np.shares_memory(current, previous) and not np.shares_memory(current, changed)
    np.testing.assert_array_equal(previous, before)
    np.testing.assert_array_equal(changed, original)


@pytest.mark.parametrize("failure", ["wrong_id", "wrong_origin", "outside_changed", "ocr", "crop_edge", "old_text_missing"])
def test_regional_inconsistencies_hold_old_image_and_force_next_full(manager, failure):
    start = frame()
    old = block("Parola: DemoStage6!", (80, 70, 85, 18))
    assert submit(manager, 1, start, (old,))
    approved = manager.output()
    changed = start.copy()
    changed[62 if failure == "old_text_missing" else 80, 96] = 159
    plan = manager.plan(changed)
    x, y, w, h = plan.regions[0]
    ocr = (old,)
    kwargs = {}
    if failure == "wrong_id":
        kwargs["returned_id"] = 99
    if failure == "wrong_origin":
        kwargs["reported"] = ((x + 1, y, w, h),)
    if failure == "outside_changed":
        changed[210, 210] = 77
    if failure == "ocr":
        kwargs["error"] = "prediction"
    if failure == "crop_edge":
        ocr = (block("Parola: DemoStage6!", (x + 2, y + 8, 42, 12)),)
    if failure == "old_text_missing":
        ocr = ()
    assert not submit(manager, 2, changed, ocr, plan=plan, **kwargs)
    assert manager.output().frame_id == 1 and manager.output().image is approved.image
    assert manager.output().state in (FrameState.FAILED, FrameState.STALE)
    assert manager.plan(changed).reason == "recovery"


def test_context_from_separate_unchanged_label_is_used_for_current_value(manager):
    before = frame()
    label = block("api_key:", (35, 80, 45, 13))
    old = block("SyntheticKeyA1234", (103, 80, 85, 13))
    assert submit(manager, 1, before, (label, old))
    assert manager.output().metrics.mask_count == 1
    after = before.copy()
    after[84, 167] = 220
    new = block("SyntheticKeyB5678", old.bounds)
    assert submit(manager, 2, after, (new,))
    assert not np.any(manager.output().image[80:93, 103:188])
    assert np.all(manager.output().image[80:93, 35:80] == 190)


def test_split_iban_keeps_context_and_spans_updated_regions(manager):
    before = frame()
    first = block("IBAN: TR12 0000 00A1", (28, 30, 130, 16))
    second = block("2B34 56CD E789 01", (30, 50, 125, 16))
    assert submit(manager, 1, before, (first, second))
    changed = before.copy()
    changed[63, 135] = 190 - 1
    plan = manager.plan(changed)
    assert plan.regions is not None
    touches = [item for item in (first, second) if any(contains(region, item.bounds) for region in plan.regions)]
    assert submit(manager, 2, changed, tuple(touches), plan=plan)
    assert manager.output().metrics.mask_count == 1
    assert not np.any(manager.output().image[30:66, 28:158])


def test_changed_iban_without_current_context_holds_approval_until_full_scan(manager):
    before = frame()
    old = block("IBAN: TR12 0000 00A1 2B34 56CD E789 01", (28, 30, 224, 16))
    before[30:46, 28:252] = 90
    assert submit(manager, 1, before, (old,))
    approved = manager.output()
    after = frame()
    moved = (block("IBAN: TR12 0000 00A1 2B34", (28, 62, 152, 16)),
             block("56CD E789 01", (40, 80, 116, 16)))
    for item in moved:
        x, y, w, h = item.bounds
        after[y:y+h, x:x+w] = 70
    plan = replace(manager.plan(after), regions=((17, 19, 250, 88),), reason="regional")
    assert not submit(manager, 2, after, (moved[0],), plan=plan)
    assert manager.output().frame_id == 1 and manager.output().image is approved.image
    assert manager.output().failure == "IBAN kapsamı"
    assert manager.plan(after).reason == "recovery"
    assert submit(manager, 3, after, moved)
    recovered = manager.output()
    assert recovered.metrics.mode == "full" and recovered.metrics.mask_count == 1
    np.testing.assert_array_equal(recovered.image[30:46, 28:252], after[30:46, 28:252])
    assert not np.any(recovered.image[62:96, 28:180])


def test_dxcam_access_loss_resets_regional_base_without_replacing_the_approval(manager):
    before = frame()
    assert submit(manager, 1, before)
    approved = manager.output()
    # The new backend can return identical bytes for its first frame.
    manager.fail("yakalama", reset_cache=True)
    assert manager.output().image is approved.image
    assert manager.plan(before).reason == "recovery"
    assert submit(manager, 2, before)
    assert manager.output().metrics.mode == "full"


@pytest.mark.parametrize("new", [replace(SOURCE, monitor="other"), replace(SOURCE, region=(0, 0, 320, 230))])
def test_source_and_resolution_clear_cache(manager, new):
    original = frame()
    assert submit(manager, 1, original)
    manager.change_source(new)
    assert manager.output().frame_id is None and not np.any(manager.output().image)
    assert manager.plan(original).reason == "initial"


def test_periodic_full_scan_uses_last_full_approval_even_after_regional(manager):
    original = frame()
    assert submit(manager, 1, original)
    first_at = manager.output().published_at
    changed = original.copy()
    changed[45, 50] = 180
    assert submit(manager, 2, changed)
    assert manager.plan(changed, now=first_at + CONFIG.full_interval - 0.1).regions == ()
    assert manager.plan(changed, now=first_at + CONFIG.full_interval + 0.1).reason == "periodic"


def test_worker_crop_padding_is_applied_once_and_coordinates_remap():
    image = frame()
    page = {"rec_texts": ["synthetic"], "rec_scores": [0.9], "rec_polys": [[(8, 10), (28, 10), (28, 22), (8, 22)]]}
    engine = OcrEngine(OcrConfig(scale=2, padding=37), loader=lambda: lambda _: [page])
    output = engine.scan(image, [(55, 75, 45, 35)], prepared=True)
    assert output.regions == ((55, 75, 45, 35),)
    assert output.input_sizes == ((90, 70),)
    assert output.texts[0].bounds == (59, 80, 11, 7)


def test_missing_ocr_page_is_an_error_while_a_blank_page_is_successful():
    empty_generator = OcrEngine(loader=lambda: lambda _: [])
    blank_page = OcrEngine(loader=lambda: lambda _: [{"rec_texts": [], "rec_scores": [], "rec_polys": []}])
    assert empty_generator.scan(frame()).error == "prediction"
    assert blank_page.scan(frame()).texts == () and blank_page.scan(frame()).error is None


def test_change_planning_exception_uses_full_without_replacing_previous_output(manager, monkeypatch):
    original = frame()
    assert submit(manager, 1, original)
    approved = manager.output()

    def fail(*_):
        raise RuntimeError("constituent crop unavailable")

    monkeypatch.setattr("safe_frame.choose_regions", fail)
    assert manager.plan(original).reason == "coverage"
    assert manager.output().image is approved.image


def test_output_timestamps_and_approval_frequency_ignore_waiting_and_capture_fps(manager):
    original = frame()
    assert submit(manager, 1, original)
    first = manager.output()
    changed = original.copy()
    changed[70:75, 21:25] -= 1
    assert submit(manager, 2, changed)
    second = manager.output()
    assert second.metrics.update_ms == pytest.approx(1000 * (second.published_at - first.published_at))
    assert second.metrics.update_ms > 0
    assert second.metrics.times.ocr_done <= second.metrics.times.detection_done <= second.metrics.times.masking_done
    assert second.metrics.times.masking_done <= second.metrics.times.approved
    assert manager.plan(changed).regions == ()
    assert manager.output().metrics is second.metrics


def test_session_schedules_one_active_regional_job_and_pauses_on_overlap(monkeypatch):
    class Worker:
        def __init__(self):
            self.result = None
            self.release = Event()
            self.requests = []

        @property
        def busy(self):
            return self.result is not None

        def submit(self, ident, captured, image, regions=None, *, prepared=False):
            assert not self.busy
            self.requests.append((regions, prepared))
            boxes = regions or ((0, 0, *SIZE),)
            dims = tuple((w, h) for _, _, w, h in boxes)
            self.result = Scan(ident, image.copy(), prepared, OcrResult(input_sizes=dims, regions=boxes), None)
            return True

        def poll(self, *_):
            if self.result is not None and self.release.is_set():
                self.release.clear()
                done, self.result = self.result, None
                return done
            return None

        def close(self):
            pass

    class Desktop:
        def close(self):
            pass

    def wait_for(predicate):
        limit = monotonic() + 3
        while monotonic() < limit:
            result = predicate()
            if result:
                return result
            sleep(0.005)
        pytest.fail("Bölgesel oturum beklenen duruma ulaşmadı.")

    worker = Worker()
    frames = [frame()]
    obstacle = Event()
    monitor = dict(left=0, top=0, width=SIZE[0], height=SIZE[1])
    monkeypatch.setattr(pipeline, "MSS", Desktop)
    monkeypatch.setattr(pipeline, "OcrWorker", lambda _: worker)
    monkeypatch.setattr(pipeline, "resolve_source", lambda _: (monitor, monitor))
    monkeypatch.setattr(pipeline, "capture_bgr", lambda *_: frames[-1].copy())
    monkeypatch.setattr(pipeline, "share_overlaps", lambda *_: obstacle.is_set())
    session = pipeline.CaptureSession(100, OcrConfig(), MaskPolicy(), CONFIG)
    try:
        session.configure(pipeline.SourceChoice(1, None))
        wait_for(lambda: worker.busy)
        worker.release.set()
        wait_for(lambda: (view := session.snapshot()).output and view.output.frame_id)
        approved = session.snapshot().output.image
        changed = frames[0].copy()
        changed[70:74, 75:79] = 90
        frames.append(changed)
        wait_for(lambda: len(worker.requests) == 2)
        assert worker.requests[0] == (None, False)
        assert worker.requests[1][0] and worker.requests[1][1]
        obstacle.set()
        wait_for(lambda: session.snapshot().status == "blocked")
        worker.release.set()
        sleep(0.15)
        assert len(worker.requests) == 2 and session.snapshot().output.image is approved
    finally:
        session.shutdown()
        session.join()
