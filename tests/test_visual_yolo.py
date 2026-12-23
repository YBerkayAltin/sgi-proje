from dataclasses import replace
from threading import Event
from time import monotonic, sleep

import cv2
import numpy as np
import pytest

import capture_session as pipeline
from config import OcrConfig
from masking import MaskPolicy
from ocr import OcrResult
from ocr_worker import Scan
from regional import RegionalConfig, region_view, translate
from safe_frame import CaptureSource, SafeFrameManager
from sensitive_eval import block
from test_motion import sample, shifted
from visual_yolo import (
    YOLO_CLASSES,
    YOLO_MODEL,
    YoloDetector,
    YoloHit,
    YoloResult,
    decode_yolo_outputs,
    detect_qr_codes,
    letterbox,
    yolo_score_threshold,
)


SIZE = (340, 240)
SOURCE = CaptureSource("display", (0, 0, *SIZE), (0, 0, *SIZE))


def _frame(value=190, size=SIZE):
    return np.full((size[1], size[0], 3), value, dtype=np.uint8)


def _submit(manager, frame_id, image, texts=(), *, yolo=None, plan=None):
    plan = manager.plan(image) if plan is None else plan
    assert manager.queue(frame_id, 10.0, plan=plan, captured_done_at=10.0)
    assert manager.begin(frame_id)
    regions = plan.regions or ((0, 0, *SIZE),)
    sizes = tuple((w, h) for _, _, w, h in regions)
    scan = Scan(frame_id, image, plan.regions is not None,
                OcrResult(texts, input_sizes=sizes, regions=regions),
                30.0, 10.0, 10.0, None, yolo=yolo)
    return manager.complete(scan)


def test_letterbox_preserves_aspect_ratio_and_shape():
    image = np.full((1080, 1920, 3), 200, dtype=np.uint8)
    padded, tensor, scale, pad_x, pad_y = letterbox(image, 640)
    assert padded.shape == (640, 640, 3) and padded.dtype == np.uint8
    assert tensor.shape == (1, 3, 640, 640) and tensor.dtype == np.float32
    assert scale == pytest.approx(640 / 1920)
    assert pad_x == 0 and pad_y == 140
    assert np.all(padded[:140] == 114) and np.all(padded[500:] == 114)
    assert np.all(padded[140:500] == 200)


def test_decode_yolo_standard_detection_and_nms_and_seg_masks():
    size = (640, 640)
    num_classes = len(YOLO_CLASSES)
    nm = 4
    # Layout 1: [1, 4 + C + nm, N]
    pred = np.zeros((1, 4 + num_classes + nm, 3), dtype=np.float32)
    # Candidate 0: qr_code (cls=1) at (100, 100, 80, 80) score 0.85
    pred[0, :4, 0] = (140.0, 140.0, 80.0, 80.0)
    pred[0, 4 + 1, 0] = 0.85
    pred[0, 4 + num_classes, 0] = 8.0
    # Candidate 1: overlapping qr_code (should be suppressed by NMS)
    pred[0, :4, 1] = (142.0, 142.0, 78.0, 78.0)
    pred[0, 4 + 1, 1] = 0.65
    # Candidate 2: credit_card (cls=2) below threshold -> filtered out
    pred[0, :4, 2] = (400.0, 400.0, 60.0, 40.0)
    pred[0, 4 + 2, 2] = 0.15

    proto = np.full((1, nm, 160, 160), -10.0, dtype=np.float32)
    # Activate proto channel 0 only in top-left quadrant corresponding to [100..180, 100..180] -> [25..45, 25..45]
    proto[0, 0, 25:45, 25:45] = 1.0

    det_only = decode_yolo_outputs((pred, proto), size, decode_masks=False)
    assert len(det_only) == 1
    assert det_only[0].label == "qr_code" and det_only[0].bounds == (100, 100, 80, 80)
    assert det_only[0].mask is None

    seg_hits = decode_yolo_outputs((pred, proto), size, decode_masks=True)
    assert len(seg_hits) == 1
    mask = seg_hits[0].mask
    assert mask is not None and mask.shape == (640, 640) and mask.dtype == np.bool_ and not mask.flags.writeable
    assert mask[140, 140]
    assert not mask[20, 20]


def test_decode_yolo_nms_free_layout_and_invalid_outputs():
    size = (640, 640)
    # Layout 2: [1, K, 6]
    pred = np.zeros((1, 2, 6), dtype=np.float32)
    pred[0, 0] = (50.0, 60.0, 150.0, 140.0, 0.91, 0.0)  # face
    pred[0, 1] = (200.0, 200.0, 250.0, 250.0, 0.10, 3.0)  # below threshold

    hits = decode_yolo_outputs((pred,), size)
    assert len(hits) == 1
    assert hits[0].label == "face" and hits[0].bounds == (50, 60, 100, 80)

    bad = pred.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        decode_yolo_outputs((bad,), size)

    bad_shape = np.zeros((1, 5, 5), dtype=np.float32)
    with pytest.raises(ValueError):
        decode_yolo_outputs((bad_shape,), size)


def test_detect_qr_codes_finds_synthetic_qr_and_masks_it():
    canvas = np.full((320, 420, 3), 235, dtype=np.uint8)
    qr = cv2.QRCodeEncoder_create().encode("https://example.invalid/sgi-synthetic-qr")
    scaled = cv2.resize(qr, (145, 145), interpolation=cv2.INTER_NEAREST)
    bgr_qr = cv2.cvtColor(scaled, cv2.COLOR_GRAY2BGR)
    canvas[80:225, 130:275] = bgr_qr

    hits = detect_qr_codes(canvas)
    assert len(hits) == 1
    hit = hits[0]
    assert hit.label == "qr_code" and hit.score >= 0.9
    x, y, w, h = hit.bounds
    assert x <= 140 and y <= 90 and x + w >= 265 and y + h >= 215

    manager = SafeFrameManager(
        CaptureSource("display", (0, 0, 420, 320), (0, 0, 420, 320)),
        MaskPolicy(padding=0),
        yolo=True,
    )
    assert manager.queue(1, 10.0) and manager.begin(1)
    assert manager.complete(Scan(
        1, canvas, False, OcrResult(input_sizes=((420, 320),)), 30.0, 10.0, 10.0,
        yolo=YoloResult(1, (420, 320), hits, elapsed_ms=3.5),
    ))
    out = manager.output()
    assert not region_view(out.image, hit.bounds).any()
    assert out.masks[0].origin == "yolo_model" and out.masks[0].category == "yolo:qr_code"


def test_parallel_qr_is_joined_and_cached_only_for_identical_frames(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import visual_yolo

    started, release = Event(), Event()
    calls = []
    qr = YoloHit((10, 20, 30, 30), "qr_code", 0.99)

    def detect(image):
        calls.append(int(image[0, 0, 0]))
        started.set()
        assert release.wait(2)
        return (qr,)

    class Model:
        def run(self, *_):
            assert started.wait(2)
            release.set()
            return (np.zeros((1, 4 + len(YOLO_CLASSES), 2), dtype=np.float32),)

    monkeypatch.setattr(visual_yolo, "detect_qr_codes", detect)
    detector = YoloDetector.__new__(YoloDetector)
    detector.session = Model()
    detector.input_name = "images"
    detector._last_input = None
    image = _frame(100)
    with ThreadPoolExecutor(1) as pool:
        assert detector.scan(1, image, qr_executor=pool).hits == (qr,)
        assert detector.scan(2, image.copy(), qr_executor=pool).reused
        image[0, 0] = 101
        assert not detector.scan(3, image, qr_executor=pool).reused
    assert calls == [100, 101]


def test_yolo_detector_cache_respects_include_masks_and_qr_fallback():
    class Model:
        calls = 0

        def run(self, *_):
            self.calls += 1
            return (np.zeros((1, 4 + len(YOLO_CLASSES), 2), dtype=np.float32),)

    detector = YoloDetector.__new__(YoloDetector)
    detector.session = Model()
    detector.input_name = "images"
    detector.input_size = 640
    detector.classes = YOLO_CLASSES
    detector._last_input = None

    image = _frame()
    first = detector.scan(1, image, include_masks=False, qr_fallback=False)
    assert not first.reused
    repeat = detector.scan(2, image.copy(), include_masks=False, qr_fallback=False)
    assert repeat.reused and repeat.frame_id == 2
    masks_on = detector.scan(3, image.copy(), include_masks=True, qr_fallback=False)
    assert not masks_on.reused
    assert detector.session.calls == 2


def test_face_regional_scan_publishes_without_full_retry():
    manager = SafeFrameManager(SOURCE, yolo=True, regional=RegionalConfig(context=5))
    rng = np.random.default_rng(303)
    before = _frame()
    after = before.copy()
    before[70:150, 60:165] = rng.integers(1, 255, (80, 105, 3), dtype=np.uint8)
    after[70:150, 60:165] = rng.integers(1, 255, (80, 105, 3), dtype=np.uint8)
    old = YoloHit((60, 70, 80, 80), "face", 0.99)
    new = YoloHit((85, 70, 80, 80), "face", 0.99)
    assert _submit(manager, 1, before, yolo=YoloResult(1, SIZE, (old,)))
    plan = manager.plan(after)
    assert plan.regions
    assert _submit(manager, 2, after, plan=plan, yolo=YoloResult(2, SIZE, (new,)))
    assert manager.output().frame_id == 2
    assert not manager.retry_pending
    for hit in (old, new):
        assert not region_view(manager.output().image, hit.bounds).any()


@pytest.mark.parametrize("label", ["face", "qr_code"])
def test_moving_detection_updates_without_trailing_masks(label):
    manager = SafeFrameManager(SOURCE, yolo=True)
    rng = np.random.default_rng(101)
    previous = None
    for fid, x in enumerate([20, 45, 70, 215, 20, 145, 120, 95, 70], 1):
        image = rng.integers(1, 255, (240, 340, 3), dtype=np.uint8)
        box = (x, 50, 90, 120)
        result = YoloResult(fid, SIZE, (YoloHit(box, label, 0.99),))
        assert _submit(manager, fid, image, yolo=result)
        out = manager.output()
        assert out.frame_id == fid and len(out.masks) <= 2
        assert not region_view(out.image, box).any()
        if previous:
            assert not region_view(out.image, previous).any()
        assert np.array_equal(out.image[:20], image[:20])
        previous = box


@pytest.mark.parametrize("labels", [(), ("qr_code",), ("face", "face")])
def test_missing_or_ambiguous_face_keeps_streaming_with_one_transition(labels):
    manager = SafeFrameManager(SOURCE, yolo=True)
    rng = np.random.default_rng(102)
    before, after = rng.integers(1, 255, (2, 240, 340, 3), dtype=np.uint8)
    first = YoloHit((40, 50, 90, 120), "face", 0.99)
    assert _submit(manager, 1, before, yolo=YoloResult(1, SIZE, (first,)))
    hits = tuple(YoloHit((65 + i * 10, 50, 90, 120), label, 0.99) for i, label in enumerate(labels))
    assert _submit(manager, 2, after, yolo=YoloResult(2, SIZE, hits))
    out = manager.output()
    assert out.frame_id == 2 and out.failure is None
    assert not region_view(out.image, first.bounds).any()
    assert np.array_equal(out.image[:20], after[:20])
    for hit in hits:
        assert not region_view(out.image, hit.bounds).any()
    assert _submit(manager, 3, after, yolo=YoloResult(3, SIZE, hits, reused=True))
    assert np.array_equal(manager.output().image[70, 40], after[70, 40])


@pytest.mark.parametrize("allow_unverified_guards", [False, True])
def test_qr_cursor_occlusion_respects_guard_setting(allow_unverified_guards):
    manager = SafeFrameManager(SOURCE, yolo=True, allow_unverified_guards=allow_unverified_guards)
    rng = np.random.default_rng(43)
    image = _frame()
    qr = YoloHit((50, 60, 96, 96), "qr_code", 0.99)
    region_view(image, qr.bounds)[:] = rng.integers(1, 255, (96, 96, 3), dtype=np.uint8)
    assert _submit(manager, 1, image, yolo=YoloResult(1, SIZE, (qr,)))
    for fid in (2, 3, 4, 5):
        changed = image.copy()
        changed[70:78, 65:72] = fid
        changed[:10] = fid
        if fid >= 4:
            region_view(changed, qr.bounds)[:] = rng.integers(1, 255, (96, 96, 3), dtype=np.uint8)
        accepted = _submit(manager, fid, changed, yolo=YoloResult(fid, SIZE))
        out = manager.output()
        if not allow_unverified_guards and fid < 4:
            assert not accepted
            assert out.frame_id == 1 and out.metrics.guarded_count == 0
            assert not region_view(out.image, qr.bounds).any()
            continue
        if not allow_unverified_guards and not accepted:
            assert out.frame_id == 1
            continue
        assert accepted
        assert out.frame_id == fid and not manager.retry_pending
        assert np.all(out.image[:10] == fid)
        if allow_unverified_guards:
            assert bool(region_view(out.image, qr.bounds).any()) == (fid == 5)
        else:
            assert out.metrics.guarded_count == 0


@pytest.mark.parametrize("label", ["credit_card", "id_card"])
def test_face_motion_does_not_release_unverified_card_mask(label):
    manager = SafeFrameManager(SOURCE, yolo=True)
    before, after = np.random.default_rng(77).integers(1, 255, (2, 240, 340, 3), dtype=np.uint8)
    hits = (YoloHit((20, 30, 60, 60), "face", 0.99), YoloHit((200, 50, 80, 60), label, 0.99))
    assert _submit(manager, 1, before, yolo=YoloResult(1, SIZE, hits))
    assert not _submit(manager, 2, after, yolo=YoloResult(2, SIZE))
    assert manager.output().frame_id == 1


@pytest.mark.parametrize("size", [(1920, 1080), (1111, 1921), (320, 240)])
def test_screen_face_maps_outwards_to_source_pixels(size):
    class Faces:
        def setInputSize(self, dimensions):
            self.size = dimensions

        def detect(self, image):
            assert self.size == image.shape[1::-1]
            assert max(self.size) == min(960, max(size))
            w, h = self.size
            return None, [[w / 4, h / 4, w / 2, h / 2, 0.95]]

    detector = YoloDetector.__new__(YoloDetector)
    detector._screen_face_model = "fixture"
    detector._face_detector = Faces()
    hit, = detector._screen_faces(_frame(size=size))
    x, y, w, h = hit.bounds
    assert (x, y) == (size[0] // 4, size[1] // 4)
    assert (x + w, y + h) == ((3 * size[0] + 3) // 4, (3 * size[1] + 3) // 4)


def test_yolo_screen_face_fallback_uses_original_pixels(monkeypatch):
    class Model:
        def run(self, *_):
            return (np.zeros((1, 4 + len(YOLO_CLASSES), 2), dtype=np.float32),)

    detector = YoloDetector.__new__(YoloDetector)
    detector.session = Model()
    detector.input_name = "images"
    detector._last_input = None
    detector._screen_face_model = "fixture"
    box = (12, 14, 22, 20)
    monkeypatch.setattr(detector, "_screen_faces", lambda image: (
        (YoloHit(box, "face", 0.9),) if image[0, 0, 0] == 7 else ()
    ))
    source = _frame()
    # The foreground is a face-like, non-flat patch. Flat monochrome UI
    # icons are correctly excluded by the production postfilter.
    source[14:34, 12:34] = (40, 95, 161)
    assert not detector.scan(1, source, qr_fallback=False).hits
    source[0, 0, 0] = 7
    second = detector.scan(2, source, qr_fallback=False)
    assert not second.reused and second.hits == (YoloHit(box, "face", 0.9),)
    assert detector.scan(3, source, qr_fallback=False).reused
    assert not detector.scan(4, source, include_masks=True, qr_fallback=False).hits


@pytest.mark.parametrize("problem", ["missing", "stale", "shape", "failed", "bounds", "unknown", "low_score"])
def test_yolo_fail_closed_validation_holds_previous_approved_output(problem):
    manager = SafeFrameManager(SOURCE, yolo=True)
    image = _frame()
    box = (60, 40, 80, 24)
    email = block("fake@example.invalid", (30, 140, 140, 16))
    ok_yolo = YoloResult(1, SIZE, (YoloHit(box, "credit_card", 0.88),), elapsed_ms=4.2)
    assert _submit(manager, 1, image, (email,), yolo=ok_yolo)
    assert not region_view(manager.output().image, box).any()
    assert not region_view(manager.output().image, email.bounds).any()
    assert manager.output().metrics.yolo_ms == pytest.approx(4.2)

    bad = {
        "missing": None,
        "stale": YoloResult(1, SIZE),
        "shape": YoloResult(2, (300, 240)),
        "failed": YoloResult(2, SIZE, error="RuntimeError"),
        "bounds": YoloResult(2, SIZE, (YoloHit((-4, 10, 30, 20), "face", 0.9),)),
        "unknown": YoloResult(2, SIZE, (YoloHit((10, 10, 20, 20), "not_a_class", 0.9),)),
        "low_score": YoloResult(2, SIZE, (YoloHit((10, 10, 20, 20), "face", yolo_score_threshold("face") - 0.1),)),
    }[problem]
    assert not _submit(manager, 2, image, yolo=bad)
    assert manager.output().frame_id == 1 and manager.output().failure == "YOLO görsel tespit"


@pytest.mark.parametrize("label, excluded", [("qr_code", "face"), ("face", "qr_code")])
def test_yolo_category_filter_and_shifted_motion_retention(label, excluded):
    policy = MaskPolicy(padding=0, yolo_categories=frozenset({label}))
    manager = SafeFrameManager(SOURCE, policy, regional=RegionalConfig(context=8, full_interval=10,
                                                                      max_regions=3, max_area=0.4,
                                                                      kernel=3, motion=True), yolo=True)
    image, texts = sample()
    qr_box = texts[1].bounds
    face_box = (20, 180, 40, 20)
    yolo = YoloResult(1, SIZE, (YoloHit(qr_box, label, 0.9), YoloHit(face_box, excluded, 0.9)), elapsed_ms=3.0)
    assert _submit(manager, 1, image, texts, yolo=yolo)
    out1 = manager.output()
    assert not region_view(out1.image, qr_box).any()
    assert region_view(out1.image, face_box).all()
    assert {(d.category, d.origin) for d in out1.masks if str(d.category).startswith("yolo:")} == {
        (f"yolo:{label}", "yolo_model"),
    }

    move = (0, 34)
    moved = shifted(image, move)
    plan = manager.plan(moved)
    assert plan.shift == move
    # Even if YOLO misses the QR on the shifted frame, exact shifted-pixel guard preserves the mask.
    assert _submit(manager, 2, moved, plan=plan, yolo=YoloResult(2, SIZE, reused=True))
    out2 = manager.output()
    target = translate(qr_box, move)
    assert not region_view(out2.image, target).any()
    assert [detail.bounds for detail in out2.masks if detail.category == f"yolo:{label}"] == [target]
    assert out2.metrics.yolo_reused is True
    moved_again = shifted(image, (0, 68))
    plan = manager.plan(moved_again)
    assert plan.shift == move
    assert _submit(manager, 3, moved_again, plan=plan, yolo=YoloResult(3, SIZE))
    new_target = translate(target, move)
    output = manager.output()
    assert [detail.bounds for detail in output.masks if detail.category == f"yolo:{label}"] == [new_target]
    assert not region_view(output.image, new_target).any()


@pytest.mark.parametrize("label", ["qr_code", "face"])
def test_transition_rechecks_when_source_stops_changing(label):
    manager = SafeFrameManager(SOURCE, yolo=True)
    before, after = np.random.default_rng(309).integers(1, 255, (2, 240, 340, 3), dtype=np.uint8)
    hit = YoloHit((25, 50, 70, 80), label, 0.99)
    assert _submit(manager, 1, before, yolo=YoloResult(1, SIZE, (hit,)))
    assert _submit(manager, 2, after, yolo=YoloResult(2, SIZE))
    assert not region_view(manager.output().image, hit.bounds).any()
    now = manager.approved.published_at + 0.3
    assert manager.periodic_scan_due(now)
    plan = manager.plan(after, now)
    assert plan.reason == "periodic"
    assert _submit(manager, 3, after, plan=plan, yolo=YoloResult(3, SIZE, reused=True))
    assert np.array_equal(manager.output().image, after)


def test_capture_session_toggles_yolo_without_restarting_worker(monkeypatch):
    created = []

    class Worker:
        device = "cpu"
        fallback = False
        preparing = False
        ready = True
        model_state = "ready"
        gpu_name = None

        def __init__(self, config):
            self.config = config
            self.job = None
            self.release = Event()
            created.append(self)

        @property
        def busy(self):
            return self.job is not None

        def submit(self, frame_id, captured, image, *_args, **_kwargs):
            size = image.shape[1::-1]
            yolo_res = YoloResult(frame_id, size, (YoloHit((1, 1, 3, 2), "qr_code", 0.95),), 1.2) if self.config.yolo else None
            self.job = Scan(frame_id, image.copy(), False, OcrResult(input_sizes=(size,)), None, owns_image=True, yolo=yolo_res)
            return True

        def poll(self, *_):
            if self.job is not None and self.release.is_set():
                self.release.clear()
                ready, self.job = self.job, None
                return ready
            return None

        def close(self):
            pass

    class DummyDesktop:
        def close(self):
            pass

    def wait_for(cond):
        limit = monotonic() + 3
        while monotonic() < limit:
            val = cond()
            if val:
                return val
            sleep(0.005)
        pytest.fail("Timed out waiting for condition")

    monkeypatch.setattr(pipeline, "OcrWorker", Worker)
    monkeypatch.setattr(pipeline, "MSS", DummyDesktop)
    monkeypatch.setattr(pipeline, "resolve_source",
                        lambda _c: ({"left": 0, "top": 0, "width": 16, "height": 8, "unique_id": "A"},) * 2)
    monkeypatch.setattr(pipeline, "capture_bgr", lambda *_: np.full((8, 16, 3), 150, dtype=np.uint8))
    monkeypatch.setattr(pipeline, "share_overlaps", lambda *_: False)

    session = pipeline.CaptureSession(100, OcrConfig(), MaskPolicy(padding=0))
    try:
        session.configure(pipeline.SourceChoice(1, "A"))
        wait_for(lambda: len(created) == 1 and created[0].busy)
        created[0].release.set()
        first = wait_for(lambda: out if (out := session.snapshot().output) and out.frame_id else None)
        assert np.all(first.image == 150)

        wait_for(lambda: created[0].busy)
        retired = created[0].job.frame_id
        session.set_yolo(True)
        created[0].release.set()  # Drain any pre-toggle in-flight job.
        wait_for(lambda: created[0].config.yolo and created[0].job is not None and created[0].job.frame_id > retired)
        created[0].release.set()
        second = wait_for(lambda: out if (out := session.snapshot().output)
                          and out.frame_id is not None and out.frame_id != first.frame_id else None)
        assert len(created) == 1
        assert not np.any(second.image[1:3, 1:4])
        assert np.all(second.image[5:, 8:] == 150)

        wait_for(lambda: created[0].busy)
        retired2 = created[0].job.frame_id
        session.set_yolo_categories(frozenset({"face"}))
        created[0].release.set()
        wait_for(lambda: created[0].job is not None and created[0].job.frame_id > retired2)
        created[0].release.set()
        third = wait_for(lambda: out if (out := session.snapshot().output)
                         and out.frame_id is not None and out.frame_id != second.frame_id else None)
        assert np.all(third.image == 150)
    finally:
        session.shutdown()
        session.join()


@pytest.mark.parametrize("error", [None, "prediction"])
def test_parallel_scan_joins_same_frame_even_on_ocr_failure(monkeypatch, error):
    import ocr_worker as worker

    image = _frame()
    entered, release, done = Event(), Event(), Event()

    class Engine:
        config = OcrConfig(yolo=True)
        has_predicted = True

        def scan(self, raw, regions):
            assert raw is image and entered.wait(2)
            release.set()
            return OcrResult(error=error)

    def detect(fid, raw, regional):
        assert not regional
        entered.set()
        assert release.wait(2) and raw is image
        done.set()
        return YoloResult(fid, SIZE)

    monkeypatch.setattr(worker, "_engine", Engine())
    monkeypatch.setattr(worker, "_yolo", object())
    monkeypatch.setattr(worker, "_scan_yolo", detect)
    reply, _ = worker._scan(77, image, None)
    assert done.is_set() and reply.result.error == error
    assert reply.yolo == (None if error else YoloResult(77, SIZE))


def test_ocr_worker_runs_yolo_on_scan_and_disables_crop_shortcut(monkeypatch):
    import ocr_worker
    from concurrent.futures import Future

    image = _frame()

    class Engine:
        config = OcrConfig(yolo=True)

        def scan(self, raw, regions, *, prepared=False):
            return OcrResult(regions=regions, input_sizes=(SIZE,))

    class FakeYolo:
        def scan(self, frame_id, raw, *, include_masks=False, qr_fallback=True, qr_executor=None):
            assert raw is image and not include_masks
            return YoloResult(frame_id, SIZE, (YoloHit((10, 10, 20, 15), "face", 0.8),), elapsed_ms=2.5)

    monkeypatch.setattr(ocr_worker, "_engine", Engine())
    monkeypatch.setattr(ocr_worker, "_yolo", FakeYolo())
    reply, _ = ocr_worker._scan(5, image, ((10, 10, 40, 40),), prepared=True)
    assert reply.yolo is not None and reply.yolo.frame_id == 5 and len(reply.yolo.hits) == 1

    dispatched = []
    worker = ocr_worker.OcrWorker(OcrConfig(yolo=True))
    monkeypatch.setattr(worker, "_dispatch", lambda fn, *args: (dispatched.append((fn, args)), setattr(worker, "future", Future())))
    try:
        assert worker.submit(1, 0.0, image, ((10, 10, 40, 40),), prepared=True)
        # Full frame (not _scan_crop) must be dispatched when yolo=True.
        assert dispatched[0][0].func is ocr_worker._scan
        assert dispatched[0][0].keywords["yolo"] is True
    finally:
        worker.close()


@pytest.mark.skipif(not YOLO_MODEL.is_file(), reason="Exported YOLOE ONNX model not present")
def test_yolo_detector_cuda_smoke_and_repeat_cache():
    detector = YoloDetector(YOLO_MODEL, device="cuda")
    assert "CUDAExecutionProvider" in detector.session.get_providers()

    image = np.full((720, 1280, 3), 228, dtype=np.uint8)
    qr = cv2.QRCodeEncoder_create().encode("https://example.invalid/rtx5060-smoke")
    bgr_qr = cv2.cvtColor(cv2.resize(qr, (160, 160), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    image[120:280, 200:360] = bgr_qr

    res1 = detector.scan(1, image, include_masks=True, qr_fallback=True)
    assert res1.error is None and not res1.reused
    assert any(hit.label == "qr_code" for hit in res1.hits)
    for hit in res1.hits:
        if hit.mask is not None:
            assert hit.mask.shape == (720, 1280) and hit.mask.dtype == np.bool_ and not hit.mask.flags.writeable

    res2 = detector.scan(2, image.copy(), include_masks=True, qr_fallback=True)
    assert res2.reused and res2.frame_id == 2


def test_safe_frame_disabling_yolo_clears_prior_yolo_masks_cleanly():
    manager = SafeFrameManager(SOURCE, MaskPolicy(padding=0), yolo=True)
    frame1 = _frame(210)
    qr_box = (40, 30, 80, 60)
    frame1[30:90, 40:120] = 60
    yolo1 = YoloResult(1, SIZE, (YoloHit(qr_box, "qr_code", 0.95),), elapsed_ms=2.0)
    assert _submit(manager, 1, frame1, yolo=yolo1)
    assert not region_view(manager.output().image, qr_box).any()

    # Disable YOLO while keeping qr_code in policy.yolo_categories: old YOLO mask must not stick or block.
    manager.yolo = False
    manager.restart(manager.approved, visible=True)
    frame2 = frame1.copy()
    frame2[45:75, 55:105] = 180  # Non-uniform change inside former QR box.
    assert _submit(manager, 2, frame2, yolo=None)
    out2 = manager.output()
    assert out2.frame_id == 2 and out2.metrics.mask_count == 0
    np.testing.assert_array_equal(out2.image, frame2)


def test_capture_session_apply_profile_propagates_yolo_before_start_and_on_switch(monkeypatch):
    from sensitive_rules import Category

    created = []

    class Worker:
        device = "cpu"
        fallback = False
        preparing = False
        ready = True
        model_state = "ready"
        gpu_name = None

        def __init__(self, config):
            self.config = config
            self.job = None
            self.release = Event()
            created.append(self)

        @property
        def busy(self):
            return self.job is not None

        def submit(self, frame_id, captured, image, *_args, **_kwargs):
            size = image.shape[1::-1]
            yolo_res = (YoloResult(frame_id, size, (YoloHit((1, 1, 3, 2), "qr_code", 0.95),
                                                    YoloHit((8, 2, 4, 3), "face", 0.90)), 1.5)
                        if self.config.yolo else None)
            self.job = Scan(frame_id, image.copy(), False, OcrResult(input_sizes=(size,)),
                            None, owns_image=True, yolo=yolo_res)
            return True

        def poll(self, *_):
            if self.job is not None and self.release.is_set():
                self.release.clear()
                ready, self.job = self.job, None
                return ready
            return None

        def close(self):
            pass

    class DummyDesktop:
        def close(self):
            pass

    def wait_for(cond):
        limit = monotonic() + 3
        while monotonic() < limit:
            val = cond()
            if val:
                return val
            sleep(0.005)
        pytest.fail("Timed out waiting for condition")

    monkeypatch.setattr(pipeline, "OcrWorker", Worker)
    monkeypatch.setattr(pipeline, "MSS", DummyDesktop)
    monkeypatch.setattr(pipeline, "resolve_source",
                        lambda _c: ({"left": 0, "top": 0, "width": 16, "height": 8, "unique_id": "A"},) * 2)
    monkeypatch.setattr(pipeline, "capture_bgr", lambda *_: np.full((8, 16, 3), 150, dtype=np.uint8))
    monkeypatch.setattr(pipeline, "share_overlaps", lambda *_: False)

    session = pipeline.CaptureSession(100, OcrConfig(), MaskPolicy(padding=0))
    try:
        # Apply profile with YOLO=True and qr_code-only BEFORE configure/start.
        session.apply_profile("mss", "cpu", False, False, False, False, frozenset(Category),
                              padding=0, include_invalid=False, fps=60,
                              yolo=True, yolo_categories=frozenset({"qr_code"}))
        session.configure(pipeline.SourceChoice(1, "A"))
        wait_for(lambda: len(created) == 1 and created[0].busy)
        assert created[0].config.yolo is True
        created[0].release.set()
        first = wait_for(lambda: out if (out := session.snapshot().output) and out.frame_id else None)
        assert not np.any(first.image[1:3, 1:4])  # qr_code masked
        assert np.all(first.image[2:5, 8:12] == 150)  # face excluded by yolo_categories

        # Switch profile with YOLO=False -> mask clears cleanly.
        wait_for(lambda: created[0].busy)
        retired = created[0].job.frame_id
        session.apply_profile("mss", "cpu", False, False, False, False, frozenset(Category),
                              padding=0, include_invalid=False, fps=60,
                              yolo=False, yolo_categories=frozenset({"qr_code", "face"}))
        created[0].release.set()
        wait_for(lambda: not created[0].config.yolo and created[0].job is not None and created[0].job.frame_id > retired)
        created[0].release.set()
        second = wait_for(lambda: out if (out := session.snapshot().output)
                          and out.frame_id is not None and out.frame_id != first.frame_id else None)
        assert np.all(second.image == 150)
    finally:
        session.shutdown()
        session.join()


def test_ocr_worker_scan_yolo_missing_model_fails_closed_without_cpu_fallback(monkeypatch, tmp_path):
    import ocr_worker

    missing = tmp_path / "missing" / "yoloe.onnx"
    canvas = np.full((320, 420, 3), 235, dtype=np.uint8)
    qr = cv2.QRCodeEncoder_create().encode("https://example.invalid/sgi-missing-model")
    canvas[80:225, 130:275] = cv2.cvtColor(cv2.resize(qr, (145, 145), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)

    monkeypatch.setattr(ocr_worker, "_yolo", None)
    monkeypatch.setattr(ocr_worker, "YOLO_MODEL_PATH", missing)
    monkeypatch.setattr(ocr_worker, "YoloDetector", lambda: YoloDetector(missing))
    result = ocr_worker._scan_yolo(7, canvas)
    assert result.frame_id == 7 and result.size == (420, 320)
    assert result.error == "FileNotFoundError"
    assert result.hits == ()

    # GPU/CUDA init failure also fails closed (no silent CPU fallback in _scan_yolo).
    def fail_cuda():
        raise RuntimeError("ONNX Runtime CUDA oturumu açılamadı.")

    monkeypatch.setattr(ocr_worker, "_yolo", None)
    monkeypatch.setattr(ocr_worker, "YoloDetector", fail_cuda)
    cuda_fail = ocr_worker._scan_yolo(8, canvas)
    assert cuda_fail.frame_id == 8 and cuda_fail.size == (420, 320)
    assert cuda_fail.error == "RuntimeError"
    assert cuda_fail.hits == ()
