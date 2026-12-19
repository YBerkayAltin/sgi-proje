"""Comprehensive tests for experimental lighter Phase 3 camera privacy candidates and guards."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from camera_candidates import (
    HybridSam2RefreshConfig,
    HybridYoloSam2Tracker,
    YoloInstancePersonTracker,
    YoloInstanceTrackerConfig,
    validate_fresh_mask,
)
from camera_demo import DEFAULT_OPEN_VIDEOS, _read_video_frames
from camera_privacy import (
    CAMERA_PRIORITY_CLASSES,
    CameraFrameState,
    CameraPrivacyConfig,
    CameraPrivacySession,
)
from camera_session import real_background_camera_privacy_config
from masking import boxes_to_mask, dilate_mask
from sam2_tracker import (
    SAM2_TINY_CHECKPOINT,
    Sam2TinyTracker,
    TrackResult,
    TrackStatus,
    TrackerPrompt,
    probe_sam2_tiny,
)
from visual_yolo import (
    YOLO_MODEL,
    YoloDetector,
    YoloHit,
    YoloResult,
    _decode_instance_mask,
)


SIZE = (320, 240)
SPEAKER = (100, 40, 100, 160)
BYSTANDER_FAR = (10, 40, 60, 140)
OBJECT_ON_SPEAKER = (125, 90, 40, 50)


def _textured_frame(box=SPEAKER, color=(60, 110, 190), bg=(205, 210, 215), size=SIZE, seed=7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    frame = np.full((size[1], size[0], 3), bg, dtype=np.uint8)
    noise = rng.integers(-8, 9, frame.shape, dtype=np.int16)
    frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    x, y, w, h = box
    patch = np.full((h, w, 3), color, dtype=np.uint8)
    pnoise = rng.integers(-10, 11, patch.shape, dtype=np.int16)
    frame[y:y + h, x:x + w] = np.clip(patch.astype(np.int16) + pnoise, 0, 255).astype(np.uint8)
    return frame


def _mask(box, size=SIZE) -> np.ndarray:
    m = boxes_to_mask((box,), size)
    m.setflags(write=False)
    return m


def test_room_visible_crossing_hides_both_people_and_keeps_identity():
    crossing = (160, 36, 94, 156)
    entrant = _mask(crossing)
    speaker = _mask(SPEAKER)

    def detections(fid, *_):
        hits = [YoloHit(SPEAKER, "person", .96, speaker)]
        if fid == 2:
            hits.append(YoloHit(crossing, "person", .95, entrant))
        return YoloResult(fid, SIZE, tuple(hits))

    tracker = YoloInstancePersonTracker(YoloInstanceTrackerConfig(
        allow_bystander_overlap=True, verify_identity_on_overlap=True, max_frame_gap=6,
    ), is_real_model=False)
    config = real_background_camera_privacy_config(style="solid", object_style="solid", feather=0)
    session = CameraPrivacySession(SIZE, FakeYolo(detections), tracker, config)
    image = _textured_frame()
    assert not session.select_target(1, image, TrackerPrompt(box=SPEAKER)).opaque
    for fid in (2, 3):
        out = session.process_frame(fid, image)
        assert not out.opaque and out.reason == "identity_hold"
        assert not out.image[speaker | entrant].any()
        assert np.array_equal(out.image[:10, :60], image[:10, :60])
        assert session.target_selected


def test_lone_person_can_change_pose_and_recover_after_one_missed_detection():
    narrower = (110, 46, 78, 141)
    poses = {1: SPEAKER, 2: narrower, 4: narrower, 5: SPEAKER}

    def detections(fid, *_):
        box = poses.get(fid)
        return YoloResult(fid, SIZE, () if box is None else (YoloHit(box, "person", .94, _mask(box)),))

    tracker = YoloInstancePersonTracker(YoloInstanceTrackerConfig(
        allow_bystander_overlap=True, verify_identity_on_overlap=True, max_frame_gap=6,
    ), is_real_model=False)
    config = real_background_camera_privacy_config(style="solid", object_style="solid", feather=0)
    session = CameraPrivacySession(SIZE, FakeYolo(detections), tracker, config)
    assert not session.select_target(1, _textured_frame(), TrackerPrompt(box=SPEAKER)).opaque
    for fid in (2, 3, 4, 5):
        image = _textured_frame(poses.get(fid, narrower))
        out = session.process_frame(fid, image)
        assert not out.opaque and session.target_selected
        assert np.array_equal(out.image[:20], image[:20])
        if fid != 3:
            assert out.reason == "ok"
            assert np.array_equal(out.image, image)


class FakeYolo:
    is_real_model = False

    def __init__(self, handler):
        self._handler = handler

    def scan(self, frame_id: int, image: np.ndarray, *, include_masks: bool = True, qr_fallback: bool = True):
        return self._handler(frame_id, image, include_masks, qr_fallback)


class SpySam2:
    backend_name = "spy_sam2"
    is_real_model = False

    def __init__(self, handler):
        self._handler = handler
        self.select_calls: list[tuple[int, TrackerPrompt]] = []
        self.reset_calls = 0

    def select_target(self, frame_id: int, image: np.ndarray, prompt: TrackerPrompt) -> TrackResult:
        self.select_calls.append((frame_id, prompt))
        return self._handler(frame_id, image, prompt)

    def track(self, frame_id: int, image: np.ndarray) -> TrackResult:
        raise AssertionError("HybridYoloSam2Tracker must prompt SAM2 synchronously from current YOLO mask, not track().")

    def reset(self) -> None:
        self.reset_calls += 1


def _assert_immutable_independent(out, raw: np.ndarray | None = None) -> None:
    assert out.image.flags.owndata and not out.image.flags.writeable
    if raw is not None:
        assert not np.shares_memory(out.image, raw)


def _assert_opaque(out, expected_reason: str | None = None) -> None:
    assert out.state == CameraFrameState.OPAQUE_SAFE
    assert out.opaque is True
    assert out.metrics.masked_ratio == 1.0
    assert not np.any(out.image)
    if expected_reason is not None:
        assert out.reason == expected_reason
    _assert_immutable_independent(out)


# ---------------------------------------------------------------------------
# 1. Production defaults & bit-exact internal optimizations
# ---------------------------------------------------------------------------


def test_production_camera_privacy_defaults_remain_unchanged():
    cfg = CameraPrivacyConfig()
    assert cfg.style == "blur"
    assert cfg.priority_style is None
    assert cfg.mask_background is False
    assert cfg.require_yolo_person_confirmation is True
    assert cfg.fail_closed_on_bystander_overlap is True
    assert cfg.max_unconfirmed_frames == 5
    assert cfg.qr_fallback is True
    assert cfg.include_yolo_masks is True


def test_roi_cropped_decode_instance_mask_is_bit_exact_with_full_proto():
    rng = np.random.default_rng(42)
    proto = rng.standard_normal((32, 160, 160)).astype(np.float32)
    coeffs = rng.standard_normal(32).astype(np.float32)
    size = (640, 360)
    scale = 1.0
    pad_x, pad_y, input_size = 0, 140, 640

    def naive_full(bounds):
        width, height = size
        bx, by, bw, bh = bounds
        _, mh, mw = proto.shape
        logits = np.tensordot(coeffs, proto, axes=(0, 0))
        prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -80.0, 80.0)))
        sx = (scale * mw) / input_size
        sy = (scale * mh) / input_size
        inv = np.array([
            [sx, 0.0, (bx + 0.5) * sx + pad_x * (mw / input_size) - 0.5],
            [0.0, sy, (by + 0.5) * sy + pad_y * (mh / input_size) - 0.5],
        ], dtype=np.float32)
        roi_prob = cv2.warpAffine(
            prob, inv, (bw, bh),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        full = np.zeros((height, width), dtype=bool)
        full[by:by + bh, bx:bx + bw] = roi_prob >= 0.5
        return full

    test_boxes = [
        (0, 0, 40, 50),
        (600, 310, 40, 50),
        (0, 359, 1, 1),
        (639, 0, 1, 1),
        (178, 159, 286, 124),
        (471, 234, 37, 62),
        (0, 0, 640, 360),
    ]
    for box in test_boxes:
        got = _decode_instance_mask(coeffs, proto, box, size, scale, pad_x, pad_y, input_size)
        ref = naive_full(box)
        assert not got.flags.writeable
        np.testing.assert_array_equal(got, ref)


@pytest.mark.parametrize("priority_label", sorted(CAMERA_PRIORITY_CLASSES))
def test_priority_opaque_style_strictly_overrides_allow_mask_and_bystanders(priority_label):
    speaker_mask = _mask(SPEAKER)
    bystander_mask = _mask(BYSTANDER_FAR)
    obj_mask = _mask(OBJECT_ON_SPEAKER)

    def yolo_fn(fid, _img, _m, _q):
        return YoloResult(fid, SIZE, (
            YoloHit(SPEAKER, "person", 0.94, speaker_mask),
            YoloHit(BYSTANDER_FAR, "person", 0.91, bystander_mask),
            YoloHit(OBJECT_ON_SPEAKER, priority_label, 0.89, obj_mask),
        ))

    tracker = YoloInstancePersonTracker(YoloInstanceTrackerConfig(), is_real_model=False)
    cfg = CameraPrivacyConfig(
        style="blur",
        priority_style="solid",
        mask_background=True,
        mask_dilation=2,
        priority_dilation=2,
        blur_ksize=15,
        feather=2,
    )
    session = CameraPrivacySession(SIZE, FakeYolo(yolo_fn), tracker, cfg)
    raw = _textured_frame(SPEAKER, color=(70, 140, 200), bg=(180, 190, 200))
    out = session.select_target(1, raw, TrackerPrompt(box=SPEAKER))

    assert out.state == CameraFrameState.PROTECTED and not out.opaque
    _assert_immutable_independent(out, raw)
    # Priority sensitive object on top of allowed speaker MUST be 100% solid opaque black (0).
    assert not np.any(out.image[90:140, 125:165])
    # Bystander MUST be 100% solid opaque black (0).
    assert not np.any(out.image[40:180, 10:70])
    # Background uses blur (non-zero, modified vs raw).
    assert np.any(out.image[0:20, 250:310])
    # Allowed speaker region far from priority object stays raw.
    np.testing.assert_array_equal(out.image[48:75, 110:190], raw[48:75, 110:190])


# ---------------------------------------------------------------------------
# 2. Stale / delayed mask rejection guarantees
# ---------------------------------------------------------------------------


def test_validate_fresh_mask_rejects_stale_or_invalid_masks():
    m = _mask(SPEAKER)
    ok, reason, sealed = validate_fresh_mask(5, 5, m, SIZE)
    assert ok and reason is None and sealed is not None and not sealed.flags.writeable

    for bad_fid in (4, 6, None, True):
        ok_b, reason_b, sealed_b = validate_fresh_mask(bad_fid, 5, m, SIZE)  # type: ignore[arg-type]
        assert not ok_b and reason_b == "stale_mask_frame_mismatch" and sealed_b is None

    empty = np.zeros((SIZE[1], SIZE[0]), dtype=bool)
    assert validate_fresh_mask(5, 5, empty, SIZE)[:2] == (False, "empty_mask")
    assert validate_fresh_mask(5, 5, None, SIZE)[:2] == (False, "missing_mask")
    assert validate_fresh_mask(5, 5, m.astype(np.uint8), SIZE)[:2] == (False, "invalid_mask")


def test_hybrid_tracker_never_reuses_old_sam2_mask_on_subsequent_frames_and_rejects_stale_refresh():
    box1 = (80, 40, 90, 150)
    box2 = (98, 40, 90, 150)  # Shifted right by 18px (overlap IoU > 0.65)
    m1 = _mask(box1)
    m2 = _mask(box2)

    # Frame 1 SAM2 returns m1; Frame 2 is NOT a refresh frame (interval=10).
    spy = SpySam2(lambda fid, _img, _p: TrackResult(fid, SIZE, TrackStatus.TRACKED, m1, 0.96, backend="spy"))
    hybrid = HybridYoloSam2Tracker(
        spy,
        yolo_config=YoloInstanceTrackerConfig(),
        refresh_config=HybridSam2RefreshConfig(refresh_on_enroll=True, refresh_interval=10),
        is_real_model=False,
    )

    def yolo_fn(fid, _img, _m, _q):
        b, m = (box1, m1) if fid == 1 else (box2, m2)
        return YoloResult(fid, SIZE, (YoloHit(b, "person", 0.94, m),))

    cfg = CameraPrivacyConfig(style="solid", mask_background=True, mask_dilation=0, priority_dilation=0)
    session = CameraPrivacySession(SIZE, FakeYolo(yolo_fn), hybrid, cfg)

    fr1 = _textured_frame(box1, seed=1)
    out1 = session.select_target(1, fr1, TrackerPrompt(box=box1))
    assert out1.state == CameraFrameState.PROTECTED and hybrid.refresh_count == 1

    fr2 = _textured_frame(box2, seed=2)
    out2 = session.process_frame(2, fr2)
    assert out2.state == CameraFrameState.PROTECTED
    assert hybrid.refresh_count == 1  # SAM2 did NOT run on frame 2.
    # Old region x=[80..98) from frame 1's SAM2 mask MUST stay masked (0), NOT opened!
    assert not np.any(out2.image[40:190, 80:98])
    # New verified region x=[98..188) from frame 2's YOLO mask is visible.
    np.testing.assert_array_equal(out2.image[45:185, 102:184], fr2[45:185, 102:184])

    # Explicitly test delayed external SAM2 mask (mask_frame_id=1 on current_frame_id=2) -> REJECTED!
    ok_ext, reason_ext, mask_ext = hybrid.apply_external_refresh_mask(
        mask_frame_id=1,
        current_frame_id=2,
        external_mask=m1,
        current_yolo_mask=m2,
        size=SIZE,
    )
    assert not ok_ext and reason_ext == "stale_mask_frame_mismatch" and mask_ext is None
    assert hybrid.stale_mask_rejections == 1


def test_hybrid_tracker_fails_closed_when_sam2_returns_stale_frame_id():
    m1 = _mask(SPEAKER)
    # Spy SAM2 returns frame_id=1 even when asked for frame_id=2 (delayed response).
    spy = SpySam2(lambda _fid, _img, _p: TrackResult(1, SIZE, TrackStatus.TRACKED, m1, 0.95, backend="spy"))
    hybrid = HybridYoloSam2Tracker(
        spy,
        refresh_config=HybridSam2RefreshConfig(refresh_on_enroll=True, refresh_interval=1),
        is_real_model=False,
    )

    def yolo_fn(fid, _img, _m, _q):
        return YoloResult(fid, SIZE, (YoloHit(SPEAKER, "person", 0.95, m1),))

    session = CameraPrivacySession(SIZE, FakeYolo(yolo_fn), hybrid, CameraPrivacyConfig(style="solid"))
    assert session.select_target(1, _textured_frame(SPEAKER, seed=1), TrackerPrompt(box=SPEAKER)).state == CameraFrameState.PROTECTED
    out2 = session.process_frame(2, _textured_frame(SPEAKER, seed=2))
    _assert_opaque(out2, "tracker_error")
    assert hybrid.stale_mask_rejections >= 1


# ---------------------------------------------------------------------------
# 3. YoloInstancePersonTracker: no single-candidate assumption, veto-only appearance
# ---------------------------------------------------------------------------


def test_yolo_instance_tracker_rejects_single_candidate_teleport_scale_jump_and_gap():
    m1 = _mask(SPEAKER)
    far_box = (10, 20, 80, 140)
    far_mask = _mask(far_box)
    huge_box = (40, 10, 220, 220)
    huge_mask = _mask(huge_box)

    # Case A: Single candidate teleports across frame -> LOST (opaque)
    def yolo_teleport(fid, _img, _m, _q):
        if fid == 1:
            return YoloResult(1, SIZE, (YoloHit(SPEAKER, "person", 0.95, m1),))
        return YoloResult(fid, SIZE, (YoloHit(far_box, "person", 0.96, far_mask),))

    t1 = YoloInstancePersonTracker(YoloInstanceTrackerConfig(), is_real_model=False)
    s1 = CameraPrivacySession(SIZE, FakeYolo(yolo_teleport), t1, CameraPrivacyConfig(style="solid"))
    assert s1.select_target(1, _textured_frame(SPEAKER), TrackerPrompt(box=SPEAKER)).state == CameraFrameState.PROTECTED
    _assert_opaque(s1.process_frame(2, _textured_frame(far_box)), "track_lost")

    # Case B: Single candidate suddenly doubles/triples in area -> LOST (opaque)
    def yolo_scale(fid, _img, _m, _q):
        if fid == 1:
            return YoloResult(1, SIZE, (YoloHit(SPEAKER, "person", 0.95, m1),))
        return YoloResult(fid, SIZE, (YoloHit(huge_box, "person", 0.95, huge_mask),))

    t2 = YoloInstancePersonTracker(YoloInstanceTrackerConfig(), is_real_model=False)
    s2 = CameraPrivacySession(SIZE, FakeYolo(yolo_scale), t2, CameraPrivacyConfig(style="solid"))
    assert s2.select_target(1, _textured_frame(SPEAKER), TrackerPrompt(box=SPEAKER)).state == CameraFrameState.PROTECTED
    _assert_opaque(s2.process_frame(2, _textured_frame(huge_box)), "track_lost")

    # Case C: 1-frame disappearance (frame 2 empty) then single candidate returns in EXACT same box
    # with IDENTICAL pixels (bhattacharyya == 0.0) -> MUST STILL FAIL CLOSED (appearance is NOT identity proof!).
    same_frame = _textured_frame(SPEAKER, color=(60, 110, 190), seed=99)

    def yolo_gap(fid, _img, _m, _q):
        if fid == 2:
            return YoloResult(2, SIZE, ())
        return YoloResult(fid, SIZE, (YoloHit(SPEAKER, "person", 0.95, m1),))

    t3 = YoloInstancePersonTracker(YoloInstanceTrackerConfig(max_frame_gap=1), is_real_model=False)
    s3 = CameraPrivacySession(SIZE, FakeYolo(yolo_gap), t3, CameraPrivacyConfig(style="solid", max_unconfirmed_frames=2))
    assert s3.select_target(1, same_frame, TrackerPrompt(box=SPEAKER)).state == CameraFrameState.PROTECTED
    _assert_opaque(s3.process_frame(2, same_frame), "track_lost")
    # Frame 3: identical appearance & exact box, yet gap=2 > max_frame_gap=1 -> MUST stay opaque & trigger auto-reset!
    _assert_opaque(s3.process_frame(3, same_frame), "track_lost")
    assert not s3.target_selected
    # Frame 4: stays target_uninitialized until explicit re-selection!
    _assert_opaque(s3.process_frame(4, same_frame), "target_uninitialized")
    # Explicit re-selection restores protection.
    assert s3.select_target(5, same_frame, TrackerPrompt(box=SPEAKER)).state == CameraFrameState.PROTECTED


def test_yolo_instance_tracker_appearance_discontinuity_veto_catches_zero_gap_swap():
    m1 = _mask(SPEAKER)
    person_a = _textured_frame(SPEAKER, color=(30, 50, 210), seed=1)   # Red-ish person A
    person_b = _textured_frame(SPEAKER, color=(200, 180, 30), seed=2)  # Cyan/teal person B in exact same box!

    def yolo_fn(fid, _img, _m, _q):
        return YoloResult(fid, SIZE, (YoloHit(SPEAKER, "person", 0.95, m1),))

    tracker = YoloInstancePersonTracker(YoloInstanceTrackerConfig(enable_appearance_veto=True), is_real_model=False)
    session = CameraPrivacySession(SIZE, FakeYolo(yolo_fn), tracker, CameraPrivacyConfig(style="solid", max_unconfirmed_frames=2))

    assert session.select_target(1, person_a, TrackerPrompt(box=SPEAKER)).state == CameraFrameState.PROTECTED
    out2 = session.process_frame(2, person_b)
    _assert_opaque(out2, "track_ambiguous")
    assert tracker.last_diagnostic_reason == "appearance_discontinuity_veto"
    # Frame 3: unconfirmed gap now exceeds max_frame_gap=1 -> track_lost and auto-reset -> re-selection required!
    out3 = session.process_frame(3, person_b)
    _assert_opaque(out3, "track_lost")
    assert not session.target_selected
    _assert_opaque(session.process_frame(4, person_b), "target_uninitialized")


def test_yolo_instance_tracker_requires_instance_mask_and_rejects_bystander_proximity():
    m1 = _mask(SPEAKER)
    # 2px gap from SPEAKER right edge (x=200 -> 202), inside bystander_proximity_px=4 halo!
    near_bystander = (202, 50, 60, 140)
    near_mask = _mask(near_bystander)

    # Missing instance mask when require_instance_mask=True -> LOST
    t_no_mask = YoloInstancePersonTracker(YoloInstanceTrackerConfig(require_instance_mask=True), is_real_model=False)
    s_no_mask = CameraPrivacySession(
        SIZE,
        FakeYolo(lambda fid, *_: YoloResult(fid, SIZE, (YoloHit(SPEAKER, "person", 0.95, mask=None),))),
        t_no_mask,
        CameraPrivacyConfig(style="solid"),
    )
    _assert_opaque(s_no_mask.select_target(1, _textured_frame(SPEAKER), TrackerPrompt(box=SPEAKER)), "track_lost")

    # Bystander within proximity halo -> AMBIGUOUS (opaque)
    t_prox = YoloInstancePersonTracker(YoloInstanceTrackerConfig(bystander_proximity_px=4), is_real_model=False)
    s_prox = CameraPrivacySession(
        SIZE,
        FakeYolo(lambda fid, *_: YoloResult(fid, SIZE, (
            YoloHit(SPEAKER, "person", 0.95, m1),
            YoloHit(near_bystander, "person", 0.90, near_mask),
        ))),
        t_prox,
        CameraPrivacyConfig(style="solid"),
    )
    _assert_opaque(s_prox.select_target(1, _textured_frame(SPEAKER), TrackerPrompt(box=SPEAKER)), "track_ambiguous")


def test_yolo_instance_tracker_conservative_erosion_tightens_allow_mask():
    m1 = _mask(SPEAKER)
    tracker = YoloInstancePersonTracker(YoloInstanceTrackerConfig(allow_erosion_px=3), is_real_model=False)
    session = CameraPrivacySession(
        SIZE,
        FakeYolo(lambda fid, *_: YoloResult(fid, SIZE, (YoloHit(SPEAKER, "person", 0.95, m1),))),
        tracker,
        CameraPrivacyConfig(style="solid", mask_background=True, mask_dilation=0, priority_dilation=0),
    )
    raw = _textured_frame(SPEAKER)
    out = session.select_target(1, raw, TrackerPrompt(box=SPEAKER))
    assert out.state == CameraFrameState.PROTECTED
    assert out.metrics.target_area_px < int(np.count_nonzero(m1))
    # Outer 1px border of SPEAKER box MUST remain masked (0).
    assert not np.any(out.image[40, 100:200])
    assert not np.any(out.image[40:200, 100])
    # Interior stays visible.
    np.testing.assert_array_equal(out.image[50:190, 110:190], raw[50:190, 110:190])


# ---------------------------------------------------------------------------
# 4. HybridYoloSam2Tracker controlled refresh & disagreement fail-closed
# ---------------------------------------------------------------------------


def test_hybrid_tracker_controlled_periodic_refresh_and_disagreement_fail_closed():
    m1 = _mask(SPEAKER)
    tighter_sam = _mask((105, 45, 90, 150))  # Tighter interior mask (IoU ~ 0.84 with SPEAKER)
    disjoint_sam = _mask((10, 10, 40, 40))   # Disagrees with YOLO -> IoU = 0

    def sam_handler(fid, _img, _prompt):
        if fid == 7:
            return TrackResult(fid, SIZE, TrackStatus.TRACKED, disjoint_sam, 0.92, backend="spy")
        return TrackResult(fid, SIZE, TrackStatus.TRACKED, tighter_sam, 0.94, backend="spy")

    spy = SpySam2(sam_handler)
    hybrid = HybridYoloSam2Tracker(
        spy,
        yolo_config=YoloInstanceTrackerConfig(),
        refresh_config=HybridSam2RefreshConfig(refresh_on_enroll=True, refresh_interval=3, min_sam2_yolo_iou=0.45),
        is_real_model=False,
    )
    session = CameraPrivacySession(
        SIZE,
        FakeYolo(lambda fid, *_: YoloResult(fid, SIZE, (YoloHit(SPEAKER, "person", 0.94, m1),))),
        hybrid,
        CameraPrivacyConfig(style="solid", mask_background=True, mask_dilation=0, priority_dilation=0),
    )

    frame = _textured_frame(SPEAKER)
    # Frame 1 (enroll): refreshes SAM2
    out1 = session.select_target(1, frame, TrackerPrompt(box=SPEAKER))
    assert out1.state == CameraFrameState.PROTECTED
    assert out1.metrics.target_area_px == int(np.count_nonzero(tighter_sam))
    assert hybrid.refresh_frames == [1]

    # Frames 2, 3: YOLO-only (no SAM2 call)
    assert session.process_frame(2, frame).state == CameraFrameState.PROTECTED
    assert session.process_frame(3, frame).state == CameraFrameState.PROTECTED
    assert hybrid.refresh_frames == [1]

    # Frame 4 (1 + 3): periodic SAM2 refresh triggers!
    assert session.process_frame(4, frame).state == CameraFrameState.PROTECTED
    assert hybrid.refresh_frames == [1, 4]

    # Frames 5, 6: YOLO-only
    assert session.process_frame(5, frame).state == CameraFrameState.PROTECTED
    assert session.process_frame(6, frame).state == CameraFrameState.PROTECTED
    assert hybrid.refresh_frames == [1, 4]

    # Frame 7 (4 + 3): SAM2 disagrees with YOLO -> MUST fail closed opaque!
    out7 = session.process_frame(7, frame)
    _assert_opaque(out7, "track_ambiguous")
    assert hybrid.last_diagnostic_reason == "sam2_yolo_refresh_disagreement"


# ---------------------------------------------------------------------------
# 5. Real CUDA integration test (runs in .venv-webcam; skips cleanly in .venv)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not YOLO_MODEL.is_file()
    or not DEFAULT_OPEN_VIDEOS["crowd_multi"].is_file()
    or not probe_sam2_tiny(SAM2_TINY_CHECKPOINT, device="cuda").available,
    reason="Real YOLOE ONNX, SAM 2.1 Tiny CUDA runtime, or open crowd video not available",
)
def test_real_cuda_yolo_instance_and_hybrid_eliminate_crowd_mask_shrinkage():
    frames = _read_video_frames(DEFAULT_OPEN_VIDEOS["crowd_multi"], max_frames=30)
    assert len(frames) == 30
    size = frames[0].shape[1::-1]

    detector = YoloDetector(YOLO_MODEL, device="cuda")
    first = detector.scan(1, frames[0], include_masks=True, qr_fallback=False)
    persons = sorted([h for h in first.hits if h.label == "person"], key=lambda h: h.bounds[2] * h.bounds[3], reverse=True)
    rank1_box = persons[1].bounds

    # 1) Pure YOLO-instance verified tracker: no mask shrinkage on rank 1 crowd target.
    yolo_tracker = YoloInstancePersonTracker(YoloInstanceTrackerConfig(), is_real_model=True)
    cfg = CameraPrivacyConfig(style="blur", priority_style="solid", mask_dilation=4, priority_dilation=4)
    session = CameraPrivacySession(size, detector, yolo_tracker, cfg)
    areas = []
    for idx, fr in enumerate(frames, start=1):
        detector._last_input = None
        out = session.select_target(idx, fr, TrackerPrompt(box=rank1_box)) if idx == 1 else session.process_frame(idx, fr)
        _assert_immutable_independent(out, fr)
        assert out.state == CameraFrameState.PROTECTED
        areas.append(out.metrics.target_area_px)
    assert areas[-1] / areas[0] >= 0.70

    # 2) Hybrid YOLO-primary + controlled SAM2 refresh (interval=15): executes real SAM2 only on controlled frames.
    sam2 = Sam2TinyTracker(SAM2_TINY_CHECKPOINT, device="cuda")
    hybrid = HybridYoloSam2Tracker(
        sam2,
        yolo_config=YoloInstanceTrackerConfig(),
        refresh_config=HybridSam2RefreshConfig(refresh_on_enroll=True, refresh_interval=15),
        is_real_model=True,
    )
    h_session = CameraPrivacySession(size, detector, hybrid, cfg)
    h_areas = []
    for idx, fr in enumerate(frames, start=1):
        detector._last_input = None
        out = h_session.select_target(idx, fr, TrackerPrompt(box=rank1_box)) if idx == 1 else h_session.process_frame(idx, fr)
        _assert_immutable_independent(out, fr)
        assert out.state == CameraFrameState.PROTECTED
        h_areas.append(out.metrics.target_area_px)
    assert hybrid.refresh_count >= 2 and hybrid.refresh_count <= 5
    assert h_areas[-1] / h_areas[0] >= 0.70
