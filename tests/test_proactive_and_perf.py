from pathlib import Path
from types import SimpleNamespace

import numpy as np

from capture import DxgiFrameMetadata, DxgiMoveRect, _clip_rect_to_region, dominant_move_shift
from notification_shield import _WS_EX_NOACTIVATE, _WS_EX_TOPMOST, is_notification_window
from ocr import OcrResult
from ocr_worker import Scan
from rapid_adapter import CUDA_PROVIDER, TRT_PROVIDER, _cuda_session
from safe_frame import CaptureSource, SafeFrameManager
from sensitive_rules import Category
from uia_fields import _UIA_EDIT, classify_uia_element


def test_cuda_session_uses_tensorrt_fp16_when_enabled_and_available(tmp_path):
    seen_providers = []
    disabled = []
    session = SimpleNamespace(
        get_providers=lambda: [TRT_PROVIDER, CUDA_PROVIDER],
        disable_fallback=lambda: disabled.append(True),
    )

    def start(path, *, sess_options, providers):
        seen_providers.append(providers)
        return session

    runtime = SimpleNamespace(
        InferenceSession=start,
        SessionOptions=SimpleNamespace,
        GraphOptimizationLevel=SimpleNamespace(ORT_ENABLE_ALL=99),
        get_available_providers=lambda: [TRT_PROVIDER, CUDA_PROVIDER, "CPUExecutionProvider"],
    )
    cache = tmp_path / "trt-cache"
    result = _cuda_session(runtime, Path("model.onnx"), None, trt_cache=cache)
    assert result is session
    assert disabled == [True]
    assert seen_providers[0][0][0] == TRT_PROVIDER
    assert seen_providers[0][0][1]["trt_fp16_enable"] is True
    assert seen_providers[0][0][1]["trt_engine_cache_enable"] is True
    assert cache.is_dir()


def test_cuda_session_falls_back_to_cuda_if_tensorrt_init_fails(tmp_path):
    calls = []
    disabled = []
    cuda_sess = SimpleNamespace(
        get_providers=lambda: [CUDA_PROVIDER],
        disable_fallback=lambda: disabled.append(True),
    )

    def start(path, *, sess_options, providers):
        calls.append(providers[0][0])
        if providers[0][0] == TRT_PROVIDER:
            raise RuntimeError("TensorRT DLL missing")
        return cuda_sess

    runtime = SimpleNamespace(
        InferenceSession=start,
        SessionOptions=SimpleNamespace,
        GraphOptimizationLevel=SimpleNamespace(ORT_ENABLE_ALL=99),
        get_available_providers=lambda: [TRT_PROVIDER, CUDA_PROVIDER],
    )
    result = _cuda_session(runtime, Path("model.onnx"), None, trt_cache=tmp_path / "trt-cache")
    assert result is cuda_sess
    assert calls == [TRT_PROVIDER, CUDA_PROVIDER]
    assert disabled == [True]


def test_dxgi_dominant_move_shift_and_clipping():
    assert _clip_rect_to_region(100, 200, 300, 400, (50, 100), (400, 400)) == (50, 100, 200, 200)
    assert _clip_rect_to_region(0, 0, 40, 40, (50, 100), (400, 400)) is None

    scroll_up = DxgiFrameMetadata(
        move_rects=(
            DxgiMoveRect((0, 60), (0, 20, 800, 500)),
            DxgiMoveRect((10, 80), (10, 40, 200, 100)),
        )
    )
    assert dominant_move_shift(scroll_up) == (0, -40)

    diagonal = DxgiFrameMetadata(move_rects=(DxgiMoveRect((10, 10), (20, 30, 100, 100)),))
    assert dominant_move_shift(diagonal) is None

    disagree = DxgiFrameMetadata(
        move_rects=(
            DxgiMoveRect((0, 60), (0, 20, 400, 200)),
            DxgiMoveRect((0, 60), (0, 10, 400, 200)),
        )
    )
    assert dominant_move_shift(disagree) is None


def test_uia_classifier_detects_password_and_sensitive_edit_fields():
    region = (0, 0, 1920, 1080)
    pw = classify_uia_element(
        control_type=_UIA_EDIT,
        is_password=True,
        name="",
        automation_id="",
        help_text="",
        screen_rect=(100, 200, 320, 232),
        region=region,
    )
    assert pw is not None
    assert pw.category == Category.PASSWORD
    assert pw.basis == "uia-password"
    assert pw.bounds == (96, 196, 228, 40)

    iban = classify_uia_element(
        control_type=_UIA_EDIT,
        is_password=False,
        name="Alıcı IBAN Numarası",
        automation_id="ibanInput",
        help_text="",
        screen_rect=(100, 300, 400, 330),
        region=region,
    )
    assert iban is not None and iban.category == Category.IBAN

    ordinary = classify_uia_element(
        control_type=_UIA_EDIT,
        is_password=False,
        name="Arama kutusu",
        automation_id="search",
        help_text="",
        screen_rect=(100, 400, 300, 430),
        region=region,
    )
    assert ordinary is None

    fullscreen_doc = classify_uia_element(
        control_type=_UIA_EDIT,
        is_password=True,
        name="Password page",
        automation_id="",
        help_text="",
        screen_rect=(0, 0, 1900, 1000),
        region=region,
    )
    assert fullscreen_doc is None


def test_notification_shield_classifier():
    monitor = (0, 0, 1920, 1080)
    assert is_notification_window(
        class_name="Windows.UI.Core.CoreWindow",
        title="New notification",
        screen_rect=(1540, 880, 1904, 1020),
        ex_style=_WS_EX_TOPMOST,
        monitor_rect=monitor,
    )
    assert is_notification_window(
        class_name="Chrome_WidgetWin_1",
        title="WhatsApp",
        screen_rect=(1520, 860, 1900, 1010),
        ex_style=_WS_EX_TOPMOST | _WS_EX_NOACTIVATE,
        monitor_rect=monitor,
    )
    # Normal desktop window must not be flagged.
    assert not is_notification_window(
        class_name="Chrome_WidgetWin_1",
        title="WhatsApp Web - Google Chrome",
        screen_rect=(100, 50, 1500, 950),
        ex_style=0,
        monitor_rect=monitor,
    )


def test_safe_frame_applies_proactive_masks_and_records_origin():
    source = CaptureSource("mon1", (0, 0, 200, 120), (0, 0, 200, 120))
    manager = SafeFrameManager(source)
    manager.proactive_masks = ((20, 30, 60, 25),)
    frame = np.full((120, 200, 3), 240, dtype=np.uint8)
    assert manager.queue(1, 1.0)
    assert manager.begin(1)
    scan = Scan(1, frame, False, OcrResult(input_sizes=((200, 120),)), capture_fps=30.0)
    assert manager.complete(scan)
    out = manager.output()
    assert out.image is not None
    assert np.all(out.image[30:55, 20:80] == 0)
    assert np.all(out.image[0:20, 0:20] == 240)
    assert any(detail.origin == "proactive" and detail.bounds == (20, 30, 60, 25) for detail in out.masks)


def test_detect_qr_codes_handles_small_dark_mode_and_logo_qr():
    import cv2
    from visual_yolo import detect_qr_codes

    enc = cv2.QRCodeEncoder.create()
    raw = enc.encode("https://example.com/sensitive-qr-token-12345")
    for size, invert, logo in ((90, False, False), (180, True, False), (140, True, True)):
        qr = cv2.resize(raw, (size, size), interpolation=cv2.INTER_NEAREST)
        qr = cv2.copyMakeBorder(qr, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)
        bgr = cv2.cvtColor(qr, cv2.COLOR_GRAY2BGR)
        if invert:
            bgr = 255 - bgr
        if logo:
            h, w = bgr.shape[:2]
            cv2.rectangle(bgr, (w // 2 - 18, h // 2 - 18), (w // 2 + 18, h // 2 + 18), (40, 180, 60), -1)
        canvas = np.full((720, 1280, 3), 25 if invert else 240, dtype=np.uint8)
        h, w = bgr.shape[:2]
        canvas[200:200 + h, 400:400 + w] = bgr
        hits = detect_qr_codes(canvas)
        assert len(hits) == 1
        assert hits[0].label == "qr_code"


def test_sam2_motion_expanded_prompt_and_multi_point_anchors():
    from sam2_tracker import _mask_to_prompt_box_and_point

    mask = np.zeros((240, 320), dtype=bool)
    mask[40:200, 100:180] = True
    box, points, labels = _mask_to_prompt_box_and_point(mask, velocity=(12.0, 0.0))
    # Box expands outward to prevent recursive shrinkage and shifts along velocity.
    assert box[0] < 100 and box[1] < 40 and box[2] > 179 and box[3] > 199
    assert len(points) >= 2 and len(points) == len(labels)
    assert np.all(labels == 1)
    for px, py in points:
        assert mask[int(py), int(px)]


def test_sam2_propagates_low_res_logits_disambiguates_multimask_and_guards_area_jump():
    from contextlib import nullcontext
    from sam2_tracker import Sam2TinyTracker, TrackStatus, TrackerPrompt

    class StubTorch:
        bfloat16 = "bf16"
        def inference_mode(self): return nullcontext()
        def no_grad(self): return nullcontext()
        def autocast(self, *_a, **_kw): return nullcontext()

    seen_calls = []
    m1 = np.zeros((240, 320), dtype=bool)
    m1[60:180, 100:180] = True  # 120 x 80 = 9600 px
    m2_good = np.zeros((240, 320), dtype=bool)
    m2_good[60:180, 108:188] = True  # shifted +8px, same area
    m2_wrong = np.zeros((240, 320), dtype=bool)
    m2_wrong[10:90, 10:70] = True  # unrelated object with slightly higher raw score
    m3_bystander_merge = np.zeros((240, 320), dtype=bool)
    m3_bystander_merge[40:220, 40:280] = True  # ~4.5x area jump -> AMBIGUOUS!
    logits1 = np.ones((1, 256, 256), dtype=np.float32) * 2.5

    class StubPredictor:
        def __init__(self, responses):
            self.responses = list(responses)
        def set_image(self, _rgb):
            pass
        def predict(self, **kwargs):
            seen_calls.append(kwargs)
            return self.responses.pop(0)

    tracker = Sam2TinyTracker.__new__(Sam2TinyTracker)
    tracker._torch = StubTorch()
    tracker._device = "cpu"
    tracker._min_score = 0.50
    tracker._min_continuity_iou = 0.10
    tracker._min_area_ratio = 0.40
    tracker._max_area_ratio = 2.10
    tracker._last_mask = None
    tracker._last_size = None
    tracker._last_logits = None
    tracker._last_centroid = None
    tracker._velocity = (0.0, 0.0)
    tracker._predictor = StubPredictor([
        (m1[None].astype(np.float32), np.array([0.92]), logits1),
        (np.stack([m2_wrong, m2_good]).astype(np.float32), np.array([0.95, 0.90]), np.stack([logits1[0], logits1[0]])),
        (m3_bystander_merge[None].astype(np.float32), np.array([0.91]), logits1),
    ])

    frame = np.full((240, 320, 3), 120, dtype=np.uint8)
    r1 = tracker.select_target(1, frame, TrackerPrompt(box=(100, 60, 80, 120)))
    assert r1.status == TrackStatus.TRACKED

    r2 = tracker.track(2, frame)
    assert r2.status == TrackStatus.TRACKED
    # Low-res logits from frame 1 must have been passed into frame 2!
    assert "mask_input" in seen_calls[1] and seen_calls[1]["mask_input"].shape == (1, 256, 256)
    # Continuity-weighted multimask selection must pick m2_good over m2_wrong.
    assert np.array_equal(r2.mask, m2_good)

    r3 = tracker.track(3, frame)
    assert r3.status == TrackStatus.AMBIGUOUS and r3.mask is None


def test_clean_plate_ema_invisibility_and_inpaint_fallback():
    from masking import CleanPlateBackground, apply_pixel_mask

    size = (160, 120)
    room_color = np.array([45, 90, 140], dtype=np.uint8)
    bystander_color = np.array([10, 220, 20], dtype=np.uint8)

    plate = CleanPlateBackground(size, ema_alpha=0.5)
    assert plate.coverage == 0.0

    # Frame 1: clear room everywhere except (20, 20, 40, 40)
    frame1 = np.full((120, 160, 3), room_color, dtype=np.uint8)
    frame1[20:60, 20:60] = bystander_color
    occ1 = np.zeros((120, 160), dtype=bool)
    occ1[20:60, 20:60] = True
    plate.update(frame1, occ1)
    cov1 = plate.coverage
    assert 0.8 < cov1 < 1.0

    # Occupied area was never added to clean plate -> downscaled inpaint fills it with room color (no green bleed).
    bg1 = plate.render_background(frame1, occ1, occupied_mask=occ1)
    assert np.all(np.abs(bg1[30:50, 30:50].astype(int) - room_color.astype(int)) <= 5)

    # Frame 2: bystander moves right; previously occupied area is now clear and learned!
    frame2 = np.full((120, 160, 3), room_color, dtype=np.uint8)
    frame2[20:60, 90:130] = bystander_color
    occ2 = np.zeros((120, 160), dtype=bool)
    occ2[20:60, 90:130] = True
    plate.update(frame2, occ2)
    assert plate.coverage == 1.0

    # Standalone apply_pixel_mask(style="invisible") without CleanPlateBackground also removes bystander cleanly.
    erased = apply_pixel_mask(frame2, occ2, style="invisible", feather=2)
    assert np.all(np.abs(erased[30:50, 100:120].astype(int) - room_color.astype(int)) <= 6)


def test_camera_privacy_bystander_invisibility_and_blur_keeps_room_and_speaker():
    import pytest
    from camera_privacy import CameraPrivacyConfig, CameraPrivacySession
    from camera_session import real_background_camera_privacy_config
    from sam2_tracker import TrackResult, TrackStatus, TrackerPrompt
    from visual_yolo import YoloHit, YoloResult

    with pytest.raises(ValueError, match="invisible"):
        CameraPrivacyConfig(mask_background=True, style="invisible")

    size = (200, 140)
    speaker_box = (20, 20, 50, 90)
    bystander_box = (120, 20, 50, 90)
    qr_box = (30, 75, 24, 24)

    room_bgr = np.array([60, 100, 150], dtype=np.uint8)
    speaker_bgr = np.array([210, 190, 170], dtype=np.uint8)
    bystander_bgr = np.array([15, 230, 30], dtype=np.uint8)

    def _box_mask(box):
        m = np.zeros((140, 200), dtype=bool)
        x, y, w, h = box
        m[y:y + h, x:x + w] = True
        m.setflags(write=False)
        return m

    speaker_mask = _box_mask(speaker_box)
    bystander_mask = _box_mask(bystander_box)
    qr_mask = _box_mask(qr_box)

    class StubDetector:
        is_real_model = True
        def scan(self, frame_id, image, *, include_masks=True, qr_fallback=True):
            hits = [
                YoloHit(speaker_box, "person", 0.95, speaker_mask),
                YoloHit(bystander_box, "person", 0.92, bystander_mask),
            ]
            if frame_id >= 2:
                hits.append(YoloHit(qr_box, "qr_code", 0.95, qr_mask))
            return YoloResult(frame_id, size, tuple(hits))

    class StubTracker:
        backend_name = "stub-sam2"
        is_real_model = True
        def reset(self): pass
        def select_target(self, frame_id, image, prompt):
            return TrackResult(frame_id, size, TrackStatus.TRACKED, speaker_mask, 0.95, backend="stub-sam2", real_model=True)
        def track(self, frame_id, image):
            return TrackResult(frame_id, size, TrackStatus.TRACKED, speaker_mask, 0.95, backend="stub-sam2", real_model=True)

    cfg = real_background_camera_privacy_config(style="invisible", object_style="blur", feather=2)
    session = CameraPrivacySession(size, StubDetector(), StubTracker(), cfg)

    frame = np.full((140, 200, 3), room_bgr, dtype=np.uint8)
    frame[20:110, 20:70] = speaker_bgr
    frame[20:110, 120:170] = bystander_bgr
    frame[75:99, 30:54] = np.array([255, 255, 255], dtype=np.uint8)

    out1 = session.select_target(1, frame, TrackerPrompt(box=speaker_box))
    assert not out1.opaque
    # Room background preserved bit-exact, speaker preserved, bystander erased to room color!
    assert np.array_equal(out1.image[5, 5], room_bgr)
    assert np.array_equal(out1.image[35, 35], speaker_bgr)
    assert np.all(np.abs(out1.image[40:90, 130:160].astype(int) - room_bgr.astype(int)) <= 8)
    assert out1.metrics.bystander_count == 1
    assert out1.metrics.clean_plate_coverage > 0.0

    # Frame 2 adds QR inside speaker -> blurred priority overrides speaker allow_mask while bystander stays invisible.
    out2 = session.process_frame(2, frame)
    assert not out2.opaque
    assert out2.metrics.priority_hit_count == 1
    assert not np.array_equal(out2.image[87, 42], np.array([255, 255, 255], dtype=np.uint8))


def test_camera_worker_privacy_options_bump_generation_and_preserve_face_toggle():
    from camera_session import CameraPrivacyWorker

    worker = CameraPrivacyWorker(protect_selected_face=True)
    g0 = worker.snapshot().generation
    view1 = worker.set_privacy_options(mask_background=False, style="invisible")
    assert view1.generation > g0
    assert view1.presentation.opaque and view1.presentation.reason == "privacy_changed"
    assert view1.mask_background is False
    assert view1.censor_style == "invisible"
    assert view1.protect_selected_face is True

    # Toggling protect_selected_face must NOT clobber mask_background=False / style="invisible".
    view2 = worker.set_protect_selected_face(False)
    assert view2.generation > view1.generation
    assert view2.mask_background is False
    assert view2.censor_style == "invisible"
    assert view2.protect_selected_face is False


def test_real_background_mode_stays_protected_and_censors_overlapping_bystander():
    from camera_candidates import YoloInstancePersonTracker, YoloInstanceTrackerConfig
    from camera_privacy import CameraPrivacySession
    from camera_session import real_background_camera_privacy_config
    from sam2_tracker import TrackerPrompt
    from visual_yolo import YoloHit, YoloResult

    size = (200, 140)
    speaker_box = (20, 20, 60, 100)
    # Bystander partially overlaps the right edge of speaker_box!
    bystander_box = (72, 20, 60, 100)

    room_bgr = np.array([50, 90, 130], dtype=np.uint8)
    speaker_bgr = np.array([210, 190, 170], dtype=np.uint8)
    bystander_bgr = np.array([20, 235, 30], dtype=np.uint8)

    def _box_mask(box):
        m = np.zeros((140, 200), dtype=bool)
        x, y, w, h = box
        m[y:y + h, x:x + w] = True
        m.setflags(write=False)
        return m

    speaker_mask = _box_mask(speaker_box)
    bystander_mask = _box_mask(bystander_box)

    class StubDetector:
        is_real_model = True
        def scan(self, frame_id, image, *, include_masks=True, qr_fallback=True):
            hits = [YoloHit(speaker_box, "person", 0.95, speaker_mask)]
            if frame_id >= 2:
                hits.append(YoloHit(bystander_box, "person", 0.93, bystander_mask))
            return YoloResult(frame_id, size, tuple(hits))

    tracker = YoloInstancePersonTracker(
        YoloInstanceTrackerConfig(allow_bystander_overlap=True, max_frame_gap=6),
        is_real_model=True,
    )
    cfg = real_background_camera_privacy_config(style="invisible", feather=2)
    assert cfg.fail_closed_on_bystander_overlap is False
    session = CameraPrivacySession(size, StubDetector(), tracker, cfg)

    frame1 = np.full((140, 200, 3), room_bgr, dtype=np.uint8)
    frame1[20:120, 20:80] = speaker_bgr
    out1 = session.select_target(1, frame1, TrackerPrompt(box=speaker_box))
    assert not out1.opaque

    frame2 = frame1.copy()
    frame2[20:120, 72:132] = bystander_bgr
    out2 = session.process_frame(2, frame2)
    assert not out2.opaque, f"Expected PROTECTED output on entering bystander, got {out2.reason}"
    assert np.array_equal(out2.image[5, 5], room_bgr)
    assert np.array_equal(out2.image[50, 35], speaker_bgr)
    # Bystander (including overlapping edge) must be erased to room color, NOT leaked!
    assert np.all(np.abs(out2.image[40:100, 74:128].astype(int) - room_bgr.astype(int)) <= 8)


def test_face_identity_cosine_similarity_and_real_model_load():
    from face_identity import FaceIdentityVerifier, cosine_similarity

    assert cosine_similarity(np.array([1.0, 0.0]), np.array([1.0, 0.0])) == 1.0
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == 0.0
    assert cosine_similarity(np.zeros(4), np.ones(4)) == 0.0

    verifier = FaceIdentityVerifier()
    if verifier.available:
        blank = np.zeros((180, 320, 3), dtype=np.uint8)
        assert verifier.detect_faces(blank) == []
        assert not verifier.enrolled


def test_biometric_face_reid_after_leaving_frame_and_swap_veto():
    from camera_candidates import YoloInstancePersonTracker, YoloInstanceTrackerConfig
    from sam2_tracker import TrackStatus, TrackerPrompt
    from visual_yolo import YoloHit, YoloResult

    size = (200, 140)
    speaker_box = (20, 20, 50, 90)
    returned_box = (120, 20, 50, 90)  # completely different location after gap!

    def _box_mask(box):
        m = np.zeros((140, 200), dtype=bool)
        x, y, w, h = box
        m[y:y + h, x:x + w] = True
        m.setflags(write=False)
        return m

    speaker_mask = _box_mask(speaker_box)
    returned_mask = _box_mask(returned_box)

    speaker_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    impostor_vec = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    class StubFaceVerifier:
        available = True
        def __init__(self):
            self._enrolled = None
            self.next_embeddings = {}
            self.reset_calls = 0

        @property
        def enrolled(self):
            return self._enrolled is not None

        def reset(self):
            self._enrolled = None
            self.reset_calls += 1

        def enroll_from_mask(self, image, person_mask):
            self._enrolled = speaker_vec.copy()
            return True

        def extract_embeddings_for_persons(self, image, persons):
            return dict(self.next_embeddings)

        def similarity(self, embedding):
            from face_identity import cosine_similarity
            return cosine_similarity(self._enrolled, embedding)

    verifier = StubFaceVerifier()
    tracker = YoloInstancePersonTracker(
        YoloInstanceTrackerConfig(allow_bystander_overlap=True, max_frame_gap=2, face_verify_interval=1),
        is_real_model=True,
        face_verifier=verifier,
    )
    frame = np.full((140, 200, 3), 100, dtype=np.uint8)

    # 1. Enroll speaker at left side -> face embedded in RAM.
    y1 = YoloResult(1, size, (YoloHit(speaker_box, "person", 0.95, speaker_mask),))
    r1 = tracker.select_target_with_yolo(1, frame, TrackerPrompt(box=speaker_box), y1)
    assert r1.status == TrackStatus.TRACKED
    assert tracker.face_enrolled is True

    # 2. Speaker leaves frame for 20 frames (exceeds max_frame_gap=2), then returns at a new spot.
    verifier.next_embeddings = {0: speaker_vec}
    y2 = YoloResult(25, size, (YoloHit(returned_box, "person", 0.94, returned_mask),))
    r2 = tracker.track_with_yolo(25, frame, y2)
    assert r2.status == TrackStatus.TRACKED
    assert tracker.last_diagnostic_reason == "face_reidentified"
    assert tracker.last_face_similarity == 1.0

    # 3. Someone else sits in the speaker's spot -> biometric swap veto rejects as AMBIGUOUS!
    verifier.next_embeddings = {0: impostor_vec}
    y3 = YoloResult(26, size, (YoloHit(returned_box, "person", 0.94, returned_mask),))
    r3 = tracker.track_with_yolo(26, frame, y3)
    assert r3.status == TrackStatus.AMBIGUOUS
    assert tracker.last_diagnostic_reason == "face_identity_mismatch"

    # 4. Reset wipes RAM face embedding.
    tracker.reset()
    assert tracker.face_enrolled is False
    assert not verifier.enrolled
    assert verifier.reset_calls == 2





