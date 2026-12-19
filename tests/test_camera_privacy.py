from pathlib import Path

import cv2
import numpy as np
import pytest

import camera_demo
from camera_privacy import (
    CAMERA_PRIORITY_CLASSES,
    CameraFrameState,
    CameraPrivacyConfig,
    CameraPrivacySession,
    make_opaque_safe_frame,
)
from masking import boxes_to_mask
from sam2_tracker import (
    SAM2_TINY_CHECKPOINT,
    Sam2BackendUnavailableError,
    Sam2TinyTracker,
    TrackResult,
    TrackStatus,
    TrackerPrompt,
    probe_sam2_tiny,
    validate_track_result,
)
from visual_yolo import YOLO_MODEL, YoloDetector, YoloHit, YoloResult, yolo_score_threshold


SIZE = (320, 240)
SPEAKER = (100, 40, 100, 160)
BYSTANDER_FAR = (10, 40, 60, 140)
BYSTANDER_OVERLAP = (160, 50, 90, 140)
OBJECT_ON_SPEAKER = (125, 90, 40, 50)


def _frame(value: int = 180, size: tuple[int, int] = SIZE) -> np.ndarray:
    rng = np.random.default_rng(value)
    return rng.integers(30, 225, (size[1], size[0], 3), dtype=np.uint8)


def _mask(box, size: tuple[int, int] = SIZE) -> np.ndarray:
    m = boxes_to_mask((box,), size)
    m.setflags(write=False)
    return m


class FakeYolo:
    is_real_model = False

    def __init__(self, handler):
        self._handler = handler

    def scan(self, frame_id: int, image: np.ndarray, *, include_masks: bool = True, qr_fallback: bool = True):
        return self._handler(frame_id, image, include_masks, qr_fallback)


class FakeTracker:
    backend_name = "test_fake_tracker"
    is_real_model = False

    def __init__(self, select_fn, track_fn=None):
        self._select_fn = select_fn
        self._track_fn = track_fn or (lambda fid, img: select_fn(fid, img, None))
        self.reset_calls = 0

    def select_target(self, frame_id: int, image: np.ndarray, prompt: TrackerPrompt) -> TrackResult:
        return self._select_fn(frame_id, image, prompt)

    def track(self, frame_id: int, image: np.ndarray) -> TrackResult:
        return self._track_fn(frame_id, image)

    def reset(self) -> None:
        self.reset_calls += 1


def _assert_immutable_independent(out, raw: np.ndarray | None = None) -> None:
    assert isinstance(out.image, np.ndarray)
    assert out.image.dtype == np.uint8
    assert out.image.flags.owndata
    assert not out.image.flags.writeable
    with pytest.raises(ValueError):
        out.image[0, 0, 0] = 1
    if raw is not None:
        assert not np.shares_memory(out.image, raw)


def _assert_opaque(out, expected_reason: str, size: tuple[int, int] = SIZE, color=(0, 0, 0)) -> None:
    assert out.state == CameraFrameState.OPAQUE_SAFE
    assert out.opaque is True
    assert out.reason == expected_reason
    assert out.image.shape == (size[1], size[0], 3)
    assert np.all(out.image == np.array(color, dtype=np.uint8))
    assert out.metrics.masked_ratio == 1.0
    _assert_immutable_independent(out)


def _make_session(yolo_fn, select_fn, track_fn=None, *, config: CameraPrivacyConfig | None = None):
    cfg = config or CameraPrivacyConfig(style="solid", mask_dilation=0, priority_dilation=0)
    return CameraPrivacySession(SIZE, FakeYolo(yolo_fn), FakeTracker(select_fn, track_fn), cfg)


# ---------------------------------------------------------------------------
# 1. Tracker interface & official SAM 2.1 Tiny backend checks
# ---------------------------------------------------------------------------


def test_tracker_prompt_validation():
    prompt = TrackerPrompt(box=(10, 20, 40, 50), points=((25, 35),), point_labels=(1,))
    prompt.validate_for_size(SIZE)

    with pytest.raises(ValueError):
        TrackerPrompt()
    with pytest.raises(ValueError):
        TrackerPrompt(points=((10, 10),), point_labels=(0,))
    with pytest.raises(ValueError):
        TrackerPrompt(points=((10, 10),), point_labels=(1, 0))
    with pytest.raises(ValueError):
        TrackerPrompt(box=(True, 0, 10, 10))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TrackerPrompt(points=((400, 10),), point_labels=(1,)).validate_for_size(SIZE)


def test_probe_sam2_tiny_reports_missing_honestly_and_refuses_to_fake(tmp_path: Path):
    missing_ckpt = tmp_path / "sam2.1_hiera_tiny.pt"
    status = probe_sam2_tiny(missing_ckpt, device="cuda")
    assert status.backend == "sam2.1_hiera_tiny"
    assert status.real_model is True
    assert status.available is False
    assert any("checkpoint" in item for item in status.missing)

    with pytest.raises(Sam2BackendUnavailableError):
        Sam2TinyTracker(missing_ckpt, device="cuda")


def test_sam2_tiny_tracker_internal_continuity_and_error_handling():
    """Exercise Sam2TinyTracker tracking/continuity/fail-closed logic with a stub predictor."""
    import contextlib

    class StubTorch:
        @staticmethod
        def inference_mode():
            return contextlib.nullcontext()

        @staticmethod
        def no_grad():
            return contextlib.nullcontext()

        @staticmethod
        def autocast(*_args, **_kwargs):
            return contextlib.nullcontext()

    class StubPredictor:
        def __init__(self, responses):
            self.responses = list(responses)
            self.last_image = None

        def set_image(self, rgb):
            self.last_image = rgb

        def predict(self, **_kwargs):
            nxt = self.responses.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

    m1 = _mask(SPEAKER)
    m2_shifted = _mask((110, 40, 100, 160))
    m3_jumped = _mask((10, 10, 40, 40))  # IoU = 0 with m2 -> AMBIGUOUS

    tracker = Sam2TinyTracker.__new__(Sam2TinyTracker)
    tracker._torch = StubTorch()
    tracker._device = "cpu"
    tracker._min_score = 0.5
    tracker._min_continuity_iou = 0.15
    tracker._last_mask = None
    tracker._last_size = None
    tracker._predictor = StubPredictor([
        (m1[None].astype(np.float32), np.array([0.92]), None),
        (m2_shifted[None].astype(np.float32), np.array([0.89]), None),
        (m3_jumped[None].astype(np.float32), np.array([0.90]), None),
        (m2_shifted[None].astype(np.float32), np.array([0.20]), None),
        RuntimeError("cuda oom"),
    ])

    img = _frame(1)
    assert tracker.track(1, img).status == TrackStatus.UNINITIALIZED

    r1 = tracker.select_target(1, img, TrackerPrompt(box=SPEAKER))
    assert r1.status == TrackStatus.TRACKED and r1.real_model is True and r1.mask is not None
    assert not r1.mask.flags.writeable

    r2 = tracker.track(2, img)
    assert r2.status == TrackStatus.TRACKED

    r3 = tracker.track(3, img)
    assert r3.status == TrackStatus.AMBIGUOUS and r3.mask is None

    r4 = tracker.track(4, img)
    assert r4.status == TrackStatus.LOST

    r5 = tracker.track(5, img)
    assert r5.status == TrackStatus.FAILED and r5.error is not None


@pytest.mark.parametrize("case", [
    "frame_mismatch",
    "size_mismatch",
    "error",
    "lost",
    "ambiguous",
    "uninitialized",
    "failed",
    "nan_score",
    "low_score",
    "missing_mask",
    "wrong_dtype",
    "tiny_mask",
    "full_frame_mask",
])
def test_validate_track_result_rejects_corrupted_or_unsafe_outputs(case):
    good_mask = _mask(SPEAKER)
    tiny = np.zeros((SIZE[1], SIZE[0]), dtype=bool)
    tiny[10:12, 10:12] = True
    full = np.ones((SIZE[1], SIZE[0]), dtype=bool)

    result = {
        "frame_mismatch": TrackResult(99, SIZE, TrackStatus.TRACKED, good_mask, 0.9),
        "size_mismatch": TrackResult(1, (100, 100), TrackStatus.TRACKED, good_mask, 0.9),
        "error": TrackResult(1, SIZE, TrackStatus.TRACKED, good_mask, 0.9, error="boom"),
        "lost": TrackResult(1, SIZE, TrackStatus.LOST, None, 0.0),
        "ambiguous": TrackResult(1, SIZE, TrackStatus.AMBIGUOUS, good_mask, 0.9),
        "uninitialized": TrackResult(1, SIZE, TrackStatus.UNINITIALIZED, None, 0.0),
        "failed": TrackResult(1, SIZE, TrackStatus.FAILED, None, 0.0),
        "nan_score": TrackResult(1, SIZE, TrackStatus.TRACKED, good_mask, float("nan")),
        "low_score": TrackResult(1, SIZE, TrackStatus.TRACKED, good_mask, 0.25),
        "missing_mask": TrackResult(1, SIZE, TrackStatus.TRACKED, None, 0.9),
        "wrong_dtype": TrackResult(1, SIZE, TrackStatus.TRACKED, good_mask.astype(np.uint8), 0.9),
        "tiny_mask": TrackResult(1, SIZE, TrackStatus.TRACKED, tiny, 0.9),
        "full_frame_mask": TrackResult(1, SIZE, TrackStatus.TRACKED, full, 0.9),
    }[case]

    ok, reason, mask = validate_track_result(result, expected_frame_id=1, expected_size=SIZE)
    assert not ok and reason is not None and mask is None


# ---------------------------------------------------------------------------
# 2. New person (bystander), background mode, and immutable buffers
# ---------------------------------------------------------------------------


def test_new_bystander_person_and_face_are_masked_while_selected_person_stays_visible():
    speaker_mask = _mask(SPEAKER)
    bystander_face = (20, 45, 30, 30)
    speaker_face = (130, 50, 40, 40)

    def yolo_fn(fid, _img, _m, _q):
        hits = [
            YoloHit(SPEAKER, "person", 0.95, speaker_mask),
            YoloHit(speaker_face, "face", 0.90),
        ]
        if fid >= 2:
            hits.append(YoloHit(BYSTANDER_FAR, "person", 0.92))
            hits.append(YoloHit(bystander_face, "face", 0.88))
        return YoloResult(fid, SIZE, tuple(hits))

    def track_fn(fid, _img, _prompt=None):
        return TrackResult(fid, SIZE, TrackStatus.TRACKED, speaker_mask, 0.94, backend="fake", real_model=False)

    session = _make_session(yolo_fn, track_fn)
    raw1 = _frame(11)
    raw1_copy = raw1.copy()
    out1 = session.select_target(1, raw1, TrackerPrompt(box=SPEAKER))
    assert out1.state == CameraFrameState.PROTECTED and not out1.opaque and out1.reason == "ok"
    _assert_immutable_independent(out1, raw1)
    np.testing.assert_array_equal(raw1, raw1_copy)
    np.testing.assert_array_equal(out1.image[40:200, 100:200], raw1[40:200, 100:200])

    # Mutating raw1 after output must not affect out1.
    raw1[:] = 255
    np.testing.assert_array_equal(out1.image[40:200, 100:200], raw1_copy[40:200, 100:200])

    # Frame 2: new bystander enters disjoint from selected person.
    raw2 = _frame(12)
    out2 = session.process_frame(2, raw2)
    assert out2.state == CameraFrameState.PROTECTED and not out2.opaque
    assert out2.metrics.bystander_count == 2
    assert "bystander:person" in out2.protected_labels
    assert "bystander:face" in out2.protected_labels
    _assert_immutable_independent(out2, raw2)
    # Bystander region is solid-masked to 0; selected person and selected face remain visible.
    assert not np.any(out2.image[40:180, 10:70])
    np.testing.assert_array_equal(out2.image[40:200, 100:200], raw2[40:200, 100:200])


def test_background_mask_mode_masks_everything_except_selected_person_minus_priority():
    speaker_mask = _mask(SPEAKER)

    def yolo_fn(fid, _img, _m, _q):
        return YoloResult(fid, SIZE, (
            YoloHit(SPEAKER, "person", 0.95, speaker_mask),
            YoloHit(OBJECT_ON_SPEAKER, "credit_card", 0.91),
        ))

    def track_fn(fid, _img, _prompt=None):
        return TrackResult(fid, SIZE, TrackStatus.TRACKED, speaker_mask, 0.93)

    cfg = CameraPrivacyConfig(style="solid", mask_background=True, mask_dilation=0, priority_dilation=0)
    session = _make_session(yolo_fn, track_fn, config=cfg)
    raw = _frame(15)
    out = session.select_target(1, raw, TrackerPrompt(box=SPEAKER))

    assert out.state == CameraFrameState.PROTECTED
    _assert_immutable_independent(out, raw)
    # Background masked.
    assert not np.any(out.image[0:30, 0:80])
    # Selected person outside card remains visible.
    np.testing.assert_array_equal(out.image[45:80, 105:195], raw[45:80, 105:195])
    # Priority credit card on top of selected person is masked.
    assert not np.any(out.image[90:140, 125:165])


def test_allow_mask_is_strictly_bounded_to_yolo_confirmed_target():
    # SAM2 bleeds 40px to the right of the YOLO-confirmed person (IoU = 100/140 = 0.71 >= 0.35).
    yolo_speaker_mask = _mask(SPEAKER)
    bloated_sam_mask = _mask((100, 40, 140, 160))

    def yolo_fn(fid, _img, _m, _q):
        return YoloResult(fid, SIZE, (YoloHit(SPEAKER, "person", 0.95, yolo_speaker_mask),))

    def track_fn(fid, _img, _prompt=None):
        return TrackResult(fid, SIZE, TrackStatus.TRACKED, bloated_sam_mask, 0.93)

    cfg = CameraPrivacyConfig(style="solid", mask_background=True, mask_dilation=0, priority_dilation=0)
    session = _make_session(yolo_fn, track_fn, config=cfg)
    raw = _frame(16)
    out = session.select_target(1, raw, TrackerPrompt(box=SPEAKER))

    assert out.state == CameraFrameState.PROTECTED
    assert out.metrics.target_area_px == int(np.count_nonzero(yolo_speaker_mask))
    # Inside YOLO-confirmed person intersection: visible.
    np.testing.assert_array_equal(out.image[45:195, 105:195], raw[45:195, 105:195])
    # Leaked SAM2 region outside YOLO-confirmed person (x=200..240): MUST remain masked!
    assert not np.any(out.image[40:200, 200:240])


def test_sam_alone_cannot_disable_yolo_confirmation_and_missing_detector_fails_closed():
    with pytest.raises(ValueError):
        CameraPrivacyConfig(require_yolo_person_confirmation=False)

    speaker_mask = _mask(SPEAKER)
    tracker = FakeTracker(lambda fid, _img, _p=None: TrackResult(fid, SIZE, TrackStatus.TRACKED, speaker_mask, 0.96))

    # Missing detector (None) -> opaque safe output.
    s_none = CameraPrivacySession(SIZE, None, tracker, CameraPrivacyConfig(style="solid"))  # type: ignore[arg-type]
    _assert_opaque(s_none.select_target(1, _frame(17), TrackerPrompt(box=SPEAKER)), "yolo_error")

    # Detector returning None -> opaque safe output.
    s_null = CameraPrivacySession(SIZE, FakeYolo(lambda *_a: None), tracker, CameraPrivacyConfig(style="solid"))
    _assert_opaque(s_null.select_target(1, _frame(18), TrackerPrompt(box=SPEAKER)), "yolo_invalid")


def test_bystander_overlapping_confirmed_yolo_target_fails_closed_even_if_sam_mask_is_smaller():
    # YOLO sees full speaker (100..200), SAM2 mask only covers left half (100..155).
    # Bystander overlaps the right edge of YOLO speaker (185..245) without touching SAM2 mask.
    yolo_speaker_mask = _mask(SPEAKER)
    smaller_sam_mask = _mask((100, 40, 55, 160))
    bystander_edge = (185, 50, 60, 140)

    def yolo_fn(fid, _img, _m, _q):
        return YoloResult(fid, SIZE, (
            YoloHit(SPEAKER, "person", 0.95, yolo_speaker_mask),
            YoloHit(bystander_edge, "person", 0.90),
        ))

    def track_fn(fid, _img, _prompt=None):
        return TrackResult(fid, SIZE, TrackStatus.TRACKED, smaller_sam_mask, 0.94)

    session = _make_session(yolo_fn, track_fn)
    _assert_opaque(session.select_target(1, _frame(19), TrackerPrompt(box=SPEAKER)), "bystander_overlap")


# ---------------------------------------------------------------------------
# 3. Mask priority: YOLO phone / card / id / qr / laptop / screen / bystander > selected person
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("priority_label", sorted(CAMERA_PRIORITY_CLASSES))
@pytest.mark.parametrize("style", ["solid", "blur", "pixelate"])
def test_priority_objects_always_override_selected_person_allow_mask(priority_label, style):
    speaker_mask = _mask(SPEAKER)

    def yolo_fn(fid, _img, _m, _q):
        return YoloResult(fid, SIZE, (
            YoloHit(SPEAKER, "person", 0.96, speaker_mask),
            YoloHit(OBJECT_ON_SPEAKER, priority_label, 0.89),
        ))

    def track_fn(fid, _img, _prompt=None):
        return TrackResult(fid, SIZE, TrackStatus.TRACKED, speaker_mask, 0.95)

    cfg = CameraPrivacyConfig(
        style=style,
        mask_dilation=0,
        priority_dilation=0,
        feather=2,
        blur_ksize=15,
        pixel_size=8,
    )
    session = _make_session(yolo_fn, track_fn, config=cfg)
    raw = _frame(21)
    out = session.select_target(1, raw, TrackerPrompt(box=SPEAKER))

    assert out.state == CameraFrameState.PROTECTED
    assert out.metrics.priority_hit_count == 1
    assert f"priority:{priority_label}" in out.protected_labels
    _assert_immutable_independent(out, raw)

    # Selected person outside object + blur margin stays bit-exact.
    np.testing.assert_array_equal(out.image[42:65, 105:195], raw[42:65, 105:195])

    # Priority object overlapping selected person MUST be masked.
    obj_out = out.image[90:140, 125:165]
    obj_raw = raw[90:140, 125:165]
    if style == "solid":
        assert not np.any(obj_out)
    else:
        assert not np.array_equal(obj_out, obj_raw)


def test_bystander_priority_overrides_selected_person_when_non_opaque_overlap_mode_enabled():
    speaker_mask = _mask(SPEAKER)

    def yolo_fn(fid, _img, _m, _q):
        return YoloResult(fid, SIZE, (
            YoloHit(SPEAKER, "person", 0.95, speaker_mask),
            YoloHit(BYSTANDER_OVERLAP, "person", 0.91),
        ))

    def track_fn(fid, _img, _prompt=None):
        return TrackResult(fid, SIZE, TrackStatus.TRACKED, speaker_mask, 0.94)

    cfg = CameraPrivacyConfig(
        style="solid",
        fail_closed_on_bystander_overlap=False,
        mask_dilation=0,
        priority_dilation=0,
    )
    session = _make_session(yolo_fn, track_fn, config=cfg)
    raw = _frame(25)
    out = session.select_target(1, raw, TrackerPrompt(box=SPEAKER))

    assert out.state == CameraFrameState.PROTECTED
    # Overlap region x=[160..200), y=[50..190) MUST be masked even though it's inside SPEAKER.
    assert not np.any(out.image[50:190, 160:250])
    # Non-overlapping part of speaker stays visible.
    np.testing.assert_array_equal(out.image[50:190, 100:155], raw[50:190, 100:155])


# ---------------------------------------------------------------------------
# 4. Overlap & Ambiguity -> Opaque Safe Output
# ---------------------------------------------------------------------------


def test_bystander_person_overlap_produces_opaque_safe_output():
    speaker_mask = _mask(SPEAKER)

    def yolo_fn(fid, _img, _m, _q):
        hits = [YoloHit(SPEAKER, "person", 0.95, speaker_mask)]
        if fid == 2:
            hits.append(YoloHit(BYSTANDER_OVERLAP, "person", 0.88))
        return YoloResult(fid, SIZE, tuple(hits))

    def track_fn(fid, _img, _prompt=None):
        return TrackResult(fid, SIZE, TrackStatus.TRACKED, speaker_mask, 0.95)

    session = _make_session(yolo_fn, track_fn)
    assert session.select_target(1, _frame(31), TrackerPrompt(box=SPEAKER)).state == CameraFrameState.PROTECTED

    out2 = session.process_frame(2, _frame(32))
    _assert_opaque(out2, "bystander_overlap")


def test_two_competing_person_hits_or_two_faces_on_target_produce_opaque_safe_output():
    speaker_mask = _mask(SPEAKER)

    # Case A: Two YOLO person hits both strongly overlap allow_mask.
    def yolo_two_persons(fid, _img, _m, _q):
        return YoloResult(fid, SIZE, (
            YoloHit(SPEAKER, "person", 0.95, speaker_mask),
            YoloHit((105, 42, 95, 155), "person", 0.86),
        ))

    def track_fn(fid, _img, _prompt=None):
        return TrackResult(fid, SIZE, TrackStatus.TRACKED, speaker_mask, 0.95)

    s1 = _make_session(yolo_two_persons, track_fn)
    _assert_opaque(s1.select_target(1, _frame(33), TrackerPrompt(box=SPEAKER)), "bystander_overlap")

    # Case B: Two faces inside allow_mask (e.g., photobombing right behind speaker).
    def yolo_two_faces(fid, _img, _m, _q):
        return YoloResult(fid, SIZE, (
            YoloHit(SPEAKER, "person", 0.95, speaker_mask),
            YoloHit((115, 50, 30, 30), "face", 0.91),
            YoloHit((155, 60, 30, 30), "face", 0.87),
        ))

    s2 = _make_session(yolo_two_faces, track_fn)
    _assert_opaque(s2.select_target(1, _frame(34), TrackerPrompt(box=SPEAKER)), "multiple_faces_on_target")

    # Case C: Face partially straddling allow_mask boundary.
    def yolo_straddle_face(fid, _img, _m, _q):
        return YoloResult(fid, SIZE, (
            YoloHit(SPEAKER, "person", 0.95, speaker_mask),
            YoloHit((80, 60, 40, 40), "face", 0.89),
        ))

    s3 = _make_session(yolo_straddle_face, track_fn)
    _assert_opaque(s3.select_target(1, _frame(35), TrackerPrompt(box=SPEAKER)), "bystander_overlap")


def test_tracker_ambiguous_status_produces_opaque_safe_output():
    speaker_mask = _mask(SPEAKER)

    def yolo_fn(fid, _img, _m, _q):
        return YoloResult(fid, SIZE, (YoloHit(SPEAKER, "person", 0.95, speaker_mask),))

    def select_fn(fid, _img, _p):
        return TrackResult(fid, SIZE, TrackStatus.TRACKED, speaker_mask, 0.95)

    def track_fn(fid, _img):
        return TrackResult(fid, SIZE, TrackStatus.AMBIGUOUS, speaker_mask, 0.70)

    session = _make_session(yolo_fn, select_fn, track_fn)
    assert session.select_target(1, _frame(36), TrackerPrompt(box=SPEAKER)).state == CameraFrameState.PROTECTED
    _assert_opaque(session.process_frame(2, _frame(37)), "track_ambiguous")


# ---------------------------------------------------------------------------
# 5. Tracking loss, uninitialized target, YOLO drift check, reset
# ---------------------------------------------------------------------------


def test_uninitialized_tracking_loss_yolo_drift_and_reset_all_fail_closed():
    speaker_mask = _mask(SPEAKER)
    state = {"yolo_person": True, "track_status": TrackStatus.TRACKED}

    def yolo_fn(fid, _img, _m, _q):
        hits = (YoloHit(SPEAKER, "person", 0.94, speaker_mask),) if state["yolo_person"] else ()
        return YoloResult(fid, SIZE, hits)

    def select_fn(fid, _img, _p):
        return TrackResult(fid, SIZE, TrackStatus.TRACKED, speaker_mask, 0.94)

    def track_fn(fid, _img):
        if state["track_status"] == TrackStatus.LOST:
            return TrackResult(fid, SIZE, TrackStatus.LOST, None, 0.0)
        return TrackResult(fid, SIZE, TrackStatus.TRACKED, speaker_mask, 0.94)

    session = _make_session(yolo_fn, select_fn, track_fn)

    # Before enrollment -> opaque safe output.
    _assert_opaque(session.process_frame(1, _frame(41)), "target_uninitialized")
    assert not session.target_selected

    # Enroll cleanly -> protected.
    assert session.select_target(2, _frame(42), TrackerPrompt(box=SPEAKER)).state == CameraFrameState.PROTECTED
    assert session.target_selected

    # Tracking lost -> opaque safe output.
    state["track_status"] = TrackStatus.LOST
    _assert_opaque(session.process_frame(3, _frame(43)), "track_lost")

    # Tracker claims tracked, but YOLO sees no matching person (drift onto chair) -> opaque safe output.
    state["track_status"] = TrackStatus.TRACKED
    state["yolo_person"] = False
    _assert_opaque(session.process_frame(4, _frame(44)), "yolo_person_unconfirmed")

    # Both recover -> protected again.
    state["yolo_person"] = True
    assert session.process_frame(5, _frame(45)).state == CameraFrameState.PROTECTED

    # Reset -> returns to uninitialized fail-closed.
    session.reset_target()
    assert not session.target_selected
    _assert_opaque(session.process_frame(6, _frame(46)), "target_uninitialized")


def test_failed_re_enrollment_clears_previous_target_selection():
    speaker_mask = _mask(SPEAKER)

    def yolo_fn(fid, _img, _m, _q):
        if fid == 1:
            return YoloResult(fid, SIZE, (YoloHit(SPEAKER, "person", 0.95, speaker_mask),))
        return YoloResult(fid, SIZE, ())

    def track_fn(fid, _img, _p=None):
        return TrackResult(fid, SIZE, TrackStatus.TRACKED, speaker_mask, 0.95)

    session = _make_session(yolo_fn, track_fn)
    assert session.select_target(1, _frame(50), TrackerPrompt(box=SPEAKER)).state == CameraFrameState.PROTECTED
    assert session.target_selected

    # Re-enrollment fails because YOLO sees no person -> target_selected must become False.
    _assert_opaque(session.select_target(2, _frame(51), TrackerPrompt(box=SPEAKER)), "yolo_person_unconfirmed")
    assert not session.target_selected
    _assert_opaque(session.process_frame(3, _frame(52)), "target_uninitialized")


def test_sustained_unconfirmed_frames_auto_reset_prevents_silent_identity_swap():
    speaker_mask = _mask(SPEAKER)
    phase = {"mode": "normal"}

    def yolo_fn(fid, _img, _m, _q):
        if phase["mode"] == "occluded":
            return YoloResult(fid, SIZE, ())
        return YoloResult(fid, SIZE, (YoloHit(SPEAKER, "person", 0.95, speaker_mask),))

    def select_fn(fid, _img, _p):
        return TrackResult(fid, SIZE, TrackStatus.TRACKED, speaker_mask, 0.95)

    def track_fn(fid, _img):
        if phase["mode"] == "occluded":
            return TrackResult(fid, SIZE, TrackStatus.LOST, None, 0.0)
        return TrackResult(fid, SIZE, TrackStatus.TRACKED, speaker_mask, 0.94)

    tracker = FakeTracker(select_fn, track_fn)
    cfg = CameraPrivacyConfig(style="solid", max_unconfirmed_frames=3, mask_dilation=0, priority_dilation=0)
    session = CameraPrivacySession(SIZE, FakeYolo(yolo_fn), tracker, cfg)

    assert session.select_target(1, _frame(53), TrackerPrompt(box=SPEAKER)).state == CameraFrameState.PROTECTED
    assert session.target_selected

    # 3 consecutive lost/occluded frames trigger automatic target reset.
    phase["mode"] = "occluded"
    _assert_opaque(session.process_frame(2, _frame(54)), "track_lost")
    assert session.target_selected and session.unconfirmed_streak == 1
    _assert_opaque(session.process_frame(3, _frame(55)), "track_lost")
    assert session.target_selected and session.unconfirmed_streak == 2
    _assert_opaque(session.process_frame(4, _frame(56)), "track_lost")
    assert not session.target_selected and tracker.reset_calls == 1

    # Different person enters the old location -> MUST stay opaque (target_uninitialized), never silent swap.
    phase["mode"] = "normal"
    _assert_opaque(session.process_frame(5, _frame(57)), "target_uninitialized")


def test_sam2_tiny_tracker_clamps_predicted_iou_above_one():
    import contextlib

    class StubTorch:
        @staticmethod
        def inference_mode():
            return contextlib.nullcontext()

        @staticmethod
        def no_grad():
            return contextlib.nullcontext()

        @staticmethod
        def autocast(*_args, **_kwargs):
            return contextlib.nullcontext()

    class StubPredictor:
        def set_image(self, _rgb):
            pass

        def predict(self, **_kwargs):
            return _mask(SPEAKER)[None].astype(np.float32), np.array([1.03], dtype=np.float32), None

    tracker = Sam2TinyTracker.__new__(Sam2TinyTracker)
    tracker._torch = StubTorch()
    tracker._device = "cpu"
    tracker._min_score = 0.5
    tracker._min_continuity_iou = 0.1
    tracker._last_mask = None
    tracker._last_size = None
    tracker._predictor = StubPredictor()

    res = tracker.select_target(1, _frame(58), TrackerPrompt(box=SPEAKER))
    assert res.status == TrackStatus.TRACKED
    assert res.score == 1.0
    ok, reason, sealed = validate_track_result(res, expected_frame_id=1, expected_size=SIZE)
    assert ok and reason is None and sealed is not None


# ---------------------------------------------------------------------------
# 6. Wrong frame, stale frame, corrupted model outputs -> Opaque Safe Output
# ---------------------------------------------------------------------------


def test_stale_or_invalid_frames_produce_opaque_safe_output_with_fresh_buffers():
    speaker_mask = _mask(SPEAKER)

    def yolo_fn(fid, _img, _m, _q):
        return YoloResult(fid, SIZE, (YoloHit(SPEAKER, "person", 0.95, speaker_mask),))

    def track_fn(fid, _img, _p=None):
        return TrackResult(fid, SIZE, TrackStatus.TRACKED, speaker_mask, 0.95)

    session = _make_session(yolo_fn, track_fn)
    assert session.select_target(10, _frame(60), TrackerPrompt(box=SPEAKER)).state == CameraFrameState.PROTECTED

    stale_dup = session.process_frame(10, _frame(61))
    stale_old = session.process_frame(5, _frame(62))
    _assert_opaque(stale_dup, "stale_frame")
    _assert_opaque(stale_old, "stale_frame")
    assert not np.shares_memory(stale_dup.image, stale_old.image)

    _assert_opaque(session.process_frame(0, _frame(63)), "invalid_frame_id")
    _assert_opaque(session.process_frame(True, _frame(63)), "invalid_frame_id")  # type: ignore[arg-type]

    wrong_size = _frame(64, size=(160, 120))
    _assert_opaque(session.process_frame(11, wrong_size), "invalid_frame")

    wrong_dtype = _frame(65).astype(np.float32)
    _assert_opaque(session.process_frame(12, wrong_dtype), "invalid_frame")  # type: ignore[arg-type]


@pytest.mark.parametrize("problem", [
    "yolo_exception",
    "yolo_error",
    "yolo_frame_mismatch",
    "yolo_size_mismatch",
    "yolo_unknown_class",
    "yolo_low_score",
    "yolo_oob_box",
    "yolo_bad_mask_dtype",
    "tracker_exception",
    "tracker_frame_mismatch",
    "tracker_size_mismatch",
    "tracker_error",
    "tracker_corrupt_mask",
])
def test_corrupted_model_outputs_fail_closed_to_opaque_safe(problem):
    speaker_mask = _mask(SPEAKER)

    def yolo_fn(fid, _img, _m, _q):
        if fid == 1:
            return YoloResult(1, SIZE, (YoloHit(SPEAKER, "person", 0.95, speaker_mask),))
        if problem == "yolo_exception":
            raise RuntimeError("ort crash")
        if problem == "yolo_error":
            return YoloResult(fid, SIZE, error="RuntimeError")
        if problem == "yolo_frame_mismatch":
            return YoloResult(fid - 1, SIZE, (YoloHit(SPEAKER, "person", 0.95, speaker_mask),))
        if problem == "yolo_size_mismatch":
            return YoloResult(fid, (100, 100), (YoloHit((0, 0, 10, 10), "person", 0.95),))
        if problem == "yolo_unknown_class":
            return YoloResult(fid, SIZE, (YoloHit(SPEAKER, "alien_object", 0.95),))
        if problem == "yolo_low_score":
            return YoloResult(fid, SIZE, (YoloHit(SPEAKER, "person", yolo_score_threshold("person") - 0.1),))
        if problem == "yolo_oob_box":
            return YoloResult(fid, SIZE, (YoloHit((-5, 10, 40, 40), "person", 0.95),))
        if problem == "yolo_bad_mask_dtype":
            bad_mask = np.ones((SIZE[1], SIZE[0]), dtype=np.uint8)
            return YoloResult(fid, SIZE, (YoloHit(SPEAKER, "person", 0.95, bad_mask),))
        return YoloResult(fid, SIZE, (YoloHit(SPEAKER, "person", 0.95, speaker_mask),))

    def select_fn(fid, _img, _p):
        return TrackResult(fid, SIZE, TrackStatus.TRACKED, speaker_mask, 0.95)

    def track_fn(fid, _img):
        if problem == "tracker_exception":
            raise RuntimeError("tracker crash")
        if problem == "tracker_frame_mismatch":
            return TrackResult(fid - 1, SIZE, TrackStatus.TRACKED, speaker_mask, 0.95)
        if problem == "tracker_size_mismatch":
            return TrackResult(fid, (64, 64), TrackStatus.TRACKED, speaker_mask, 0.95)
        if problem == "tracker_error":
            return TrackResult(fid, SIZE, TrackStatus.FAILED, None, 0.0, error="cuda fault")
        if problem == "tracker_corrupt_mask":
            return TrackResult(fid, SIZE, TrackStatus.TRACKED, np.ones((SIZE[1], SIZE[0]), dtype=bool), 0.95)
        return TrackResult(fid, SIZE, TrackStatus.TRACKED, speaker_mask, 0.95)

    session = _make_session(yolo_fn, select_fn, track_fn)
    assert session.select_target(1, _frame(70), TrackerPrompt(box=SPEAKER)).state == CameraFrameState.PROTECTED

    out2 = session.process_frame(2, _frame(71))
    assert out2.state == CameraFrameState.OPAQUE_SAFE and out2.opaque is True
    assert not np.any(out2.image)
    _assert_immutable_independent(out2)


def test_make_opaque_safe_frame_is_immutable_and_custom_color():
    frame = make_opaque_safe_frame((40, 30), (12, 34, 56))
    assert frame.shape == (30, 40, 3) and frame.dtype == np.uint8
    assert frame.flags.owndata and not frame.flags.writeable
    assert np.all(frame == np.array((12, 34, 56), dtype=np.uint8))


# ---------------------------------------------------------------------------
# 7. Headless demo & Real local YOLO CUDA integration test
# ---------------------------------------------------------------------------


def test_headless_synthetic_demo_separates_fixture_from_real_model():
    report = camera_demo.run_synthetic_demo()
    assert report["mode"] == "synthetic"
    assert report["real_model_used"] is False
    by_name = {entry["scenario"]: entry for entry in report["scenarios"]}
    assert by_name["enroll_selected_person"]["state"] == "protected"
    assert by_name["new_bystander_disjoint"]["bystanders"] == 1
    assert by_name["priority_phone_over_speaker"]["priority_hits"] == 1
    assert by_name["bystander_overlap_fail_closed"]["opaque"] is True
    assert by_name["track_lost_fail_closed"]["opaque"] is True
    assert by_name["track_recovered"]["state"] == "protected"
    assert by_name["corrupted_yolo_fail_closed"]["opaque"] is True
    for entry in report["scenarios"]:
        assert entry["yolo_real_model"] is False
        assert entry["tracker_real_model"] is False


OPEN_BUS_SAMPLE = (
    Path(__file__).resolve().parents[1]
    / "misc/YOLO_Uygulamalar_Ogrenci/YOLO_Uygulamalar_Ogrenci/ornekler/bus.jpg"
)
OPEN_POSE_VIDEO = (
    Path(__file__).resolve().parents[1]
    / "misc/YOLO_Uygulamalar_Ogrenci/YOLO_Uygulamalar_Ogrenci/ornekler/solution_ci_pose_demo.mp4"
)


@pytest.mark.skipif(
    not YOLO_MODEL.is_file() or not OPEN_BUS_SAMPLE.is_file(),
    reason="Real local YOLOE ONNX model or open-use bus.jpg sample not present",
)
def test_real_yolo_onnx_cuda_camera_privacy_smoke_on_open_sample():
    image = cv2.imread(str(OPEN_BUS_SAMPLE), cv2.IMREAD_COLOR)
    assert image is not None
    size = image.shape[1::-1]

    detector = YoloDetector(YOLO_MODEL, device="cuda")
    assert "CUDAExecutionProvider" in detector.session.get_providers()

    scan = detector.scan(1, image, include_masks=True, qr_fallback=True)
    assert scan.error is None
    persons = [h for h in scan.hits if h.label == "person"]
    assert len(persons) >= 2

    # Choose one detected person as fixture target; other detected people must be treated as bystanders.
    chosen = max(persons, key=lambda h: h.bounds[2] * h.bounds[3])
    chosen_mask = chosen.mask if (chosen.mask is not None and np.any(chosen.mask)) else boxes_to_mask((chosen.bounds,), size)
    fixture_tracker = camera_demo._SingleSampleFixtureTracker(chosen_mask, score=chosen.score)

    session = CameraPrivacySession(
        size,
        detector,
        fixture_tracker,
        CameraPrivacyConfig(style="blur", mask_dilation=4, priority_dilation=4),
    )
    detector._last_input = None
    out = session.select_target(1, image, TrackerPrompt(box=chosen.bounds))
    _assert_immutable_independent(out, image)
    assert out.metrics.yolo_real_model is True
    assert out.metrics.tracker_real_model is False
    # Either protected with bystanders masked, or fail-closed opaque if YOLO person masks overlap in bus.jpg.
    if out.state == CameraFrameState.PROTECTED:
        assert out.metrics.bystander_count >= 1
        assert out.metrics.masked_ratio > 0.0
    else:
        assert out.opaque is True and out.reason in ("bystander_overlap", "multiple_faces_on_target")


@pytest.mark.skipif(
    not YOLO_MODEL.is_file() or not OPEN_POSE_VIDEO.is_file() or not probe_sam2_tiny(SAM2_TINY_CHECKPOINT, device="cuda").available,
    reason="Real official SAM 2.1 Tiny CUDA runtime, YOLOE ONNX model, or open-use pose video not available",
)
def test_real_sam2_tiny_and_yolo_cuda_moving_sequence_and_detector_fail_closed():
    frames = camera_demo._read_video_frames(OPEN_POSE_VIDEO, max_frames=8)
    assert len(frames) == 8
    size = frames[0].shape[1::-1]

    detector = YoloDetector(YOLO_MODEL, device="cuda")
    tracker = Sam2TinyTracker(SAM2_TINY_CHECKPOINT, device="cuda")
    assert "CUDAExecutionProvider" in detector.session.get_providers()

    first_scan = detector.scan(1, frames[0], include_masks=True, qr_fallback=False)
    persons = [h for h in first_scan.hits if h.label == "person"]
    assert len(persons) >= 1
    chosen = max(persons, key=lambda h: h.score)

    fault_detector = camera_demo._FaultInjectingRealYoloWrapper(detector, error_frames={6}, empty_frames={7})
    session = CameraPrivacySession(
        size,
        fault_detector,
        tracker,
        CameraPrivacyConfig(style="blur", mask_dilation=4, priority_dilation=4, max_unconfirmed_frames=5),
    )

    out1 = session.select_target(1, frames[0], TrackerPrompt(box=chosen.bounds))
    _assert_immutable_independent(out1, frames[0])
    assert out1.state == CameraFrameState.PROTECTED
    assert out1.metrics.yolo_real_model is True and out1.metrics.tracker_real_model is True
    assert out1.metrics.tracker_backend == "sam2.1_hiera_tiny"

    for fid in range(2, 6):
        out = session.process_frame(fid, frames[fid - 1])
        _assert_immutable_independent(out, frames[fid - 1])
        assert out.state == CameraFrameState.PROTECTED
        assert out.metrics.tracker_score >= 0.50

    # Frame 6: detector error while real SAM2 still tracks -> MUST fail closed opaque!
    _assert_opaque(session.process_frame(6, frames[5]), "yolo_error", size=size)
    # Frame 7: detector misses person while real SAM2 still tracks -> MUST fail closed opaque!
    _assert_opaque(session.process_frame(7, frames[6]), "yolo_person_unconfirmed", size=size)
    # Frame 8: real detector recovers (streak 2 < 5) -> protected again!
    out8 = session.process_frame(8, frames[7])
    assert out8.state == CameraFrameState.PROTECTED
