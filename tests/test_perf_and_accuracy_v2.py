"""Tests for stability, FPS, and mask-accuracy improvements."""
from __future__ import annotations

import numpy as np

from camera_privacy import CameraPrivacyConfig, CameraPrivacySession
from camera_session import OpenCvCameraSource, real_background_camera_privacy_config
from face_identity import FaceIdentityVerifier
from ocr import OcrResult, OcrText
from regional import pixel_changes, pixel_changes_in_regions
from sensitive import analyze_sensitive
from sensitive_rules import Category, Status, find_matches, iban_with_ocr_digit_fixes
from visual_yolo import YoloHit, YoloResult


def _ocr_block(text: str, x: int, y: int, w: int, h: int, conf: float = 0.95) -> OcrText:
    poly = ((x, y), (x + w - 1, y), (x + w - 1, y + h - 1), (x, y + h - 1))
    return OcrText(text, conf, poly, (x, y, w, h))


def test_iban_ocr_digit_and_prefix_noise_tolerance():
    # Valid TR IBAN: TR330006100519786457841326
    garbled = "TR33OO06100519786457841326"
    assert iban_with_ocr_digit_fixes(garbled) == "TR330006100519786457841326"

    matches = list(find_matches(f"IBAN: {garbled}", set()))
    iban_hits = [m for m in matches if m.category == Category.IBAN and m.status == Status.SUSPECTED]
    assert len(iban_hits) == 1
    assert iban_hits[0].value == "TR330006100519786457841326"

    # OCR misreads TR prefix as IR beside IBAN label
    prefix_noise = list(find_matches("IBAN: IR33 0006 1005 1978 6457 8413 26", set()))
    assert any(m.category == Category.IBAN and m.status == Status.SUSPECTED
               and m.value == "TR330006100519786457841326" for m in prefix_noise)

    # Without IBAN label, random IR... does not trigger false positive
    no_label = list(find_matches("IR33 0006 1005 1978 6457 8413 26", set()))
    assert not any(m.category == Category.IBAN for m in no_label)


def test_extended_known_api_key_patterns():
    samples = [
        "AIza" + "Ab9" * 11 + "Ac",
        "sk-ant-api03-" + "Ab9" * 10,
        "sk_test_" + "Ab9" * 10,
        "xoxb-" + "1234567890-" * 2 + "Ab9" * 8,
    ]
    for token in samples:
        hits = [m for m in find_matches(f"key={token}", set()) if m.category == Category.API_KEY]
        assert hits, f"Expected API_KEY match for {token}"


def test_split_same_line_iban_across_wider_gap_is_masked():
    # Two OCR boxes on the same line separated by 45px (> 2*h = 32px)
    b1 = _ocr_block("TR33 0006 1005", 20, 40, 140, 16)
    b2 = _ocr_block("1978 6457 8413 26", 205, 40, 160, 16)
    res = analyze_sensitive(1, OcrResult(texts=(b1, b2)), (640, 360))
    iban_findings = [f for f in res.findings if f.category == Category.IBAN and f.status == Status.VERIFIED]
    assert len(iban_findings) == 1
    assert len(iban_findings[0].sources) == 2


def test_face_identity_multi_pose_gallery_and_reset():
    verifier = FaceIdentityVerifier(max_gallery_size=3)
    v1 = np.zeros(128, dtype=np.float32)
    v1[0] = 1.0
    verifier._enrolled = v1
    verifier._gallery = [v1]

    # Too similar (> 0.90) is not duplicated
    v_same = v1.copy()
    assert not verifier.update_gallery(v_same)
    assert verifier.gallery_size == 1

    # Different angle (~0.71 cosine similarity) is added
    v2 = np.zeros(128, dtype=np.float32)
    v2[0] = 0.71
    v2[1] = 0.7042
    assert verifier.update_gallery(v2)
    assert verifier.gallery_size == 2

    # Stranger (< 0.52 similarity) is rejected from gallery
    stranger = np.zeros(128, dtype=np.float32)
    stranger[2] = 1.0
    assert not verifier.update_gallery(stranger)
    assert verifier.gallery_size == 2

    # Reset wipes all embeddings
    verifier.reset()
    assert not verifier.enrolled
    assert verifier.gallery_size == 0


def test_pixel_changes_in_regions_matches_full_diff_inside_dirty_rects():
    before = np.zeros((360, 640, 3), dtype=np.uint8)
    after = before.copy()
    after[50:90, 100:180] = 255

    full = pixel_changes(before, after)
    fast = pixel_changes_in_regions(before, after, ((90, 40, 100, 60),))
    assert np.array_equal(full, fast)


def test_real_background_config_enables_velocity_dilation():
    cfg = real_background_camera_privacy_config()
    assert cfg.bystander_velocity_dilation_max > 0


def test_camera_source_reconnect_after_transient_failures(monkeypatch):
    class FakeCap:
        opens = 0
        def __init__(self, fail_reads: int):
            self.fail_reads = fail_reads
            self.reads = 0
            self.props = {}
        def isOpened(self):
            return True
        def set(self, prop, val):
            self.props[prop] = val
            return True
        def read(self):
            self.reads += 1
            if self.reads <= self.fail_reads:
                return False, None
            return True, np.zeros((360, 640, 3), dtype=np.uint8)
        def release(self):
            pass

    caps = [FakeCap(fail_reads=10), FakeCap(fail_reads=0)]
    def fake_vc(*args, **kwargs):
        return caps.pop(0)

    monkeypatch.setattr("camera_session.cv2.VideoCapture", fake_vc)
    src = OpenCvCameraSource(device_index=0)
    src.open()
    for _ in range(4):
        ok, frame = src.read()
        assert not ok and frame is None
    # 5th failure triggers automatic reconnect and succeeds
    ok, frame = src.read()
    assert ok and frame is not None
    src.close()


def test_full_scan_white_on_white_tab_switch_does_not_fail_coverage():
    from masking import MaskPolicy
    from ocr_worker import Scan
    from regional import Plan, RegionalConfig
    from safe_frame import CaptureSource, SafeFrameManager

    size = (640, 360)
    manager = SafeFrameManager(CaptureSource("monitor", 1, (0, 0, *size), size), MaskPolicy(),
                               regional=RegionalConfig(enabled=True))

    before = np.full((360, 640, 3), 255, dtype=np.uint8)
    before[115:124, 68:230:2] = 40
    old_block = _ocr_block("export@example.invalid", 60, 110, 180, 20)
    plan1 = manager.plan(before)
    assert manager.queue(1, 0.0, plan=plan1)
    manager.begin(1)
    assert manager.complete(Scan(1, before, False, OcrResult(texts=(old_block,), input_sizes=(size,)), 30.0))

    # White-on-white tab switch: completely different content at the old box
    after = np.full((360, 640, 3), 255, dtype=np.uint8)
    after[112:128, 70:110] = (230, 200, 180)
    new_block = _ocr_block("Dashboard", 300, 110, 120, 20)
    plan2 = Plan(None, "full")
    assert manager.queue(2, 0.1, plan=plan2)
    manager.begin(2)
    assert manager.complete(Scan(2, after, False, OcrResult(texts=(new_block,), input_sizes=(size,)), 30.0))
    assert manager.output().frame_id == 2
    assert manager.output().failure is None


def test_password_ui_buttons_are_not_false_positives():
    # UI buttons/headings like "Şifre\nDeğiştirme", "Secret\nMenu", "API Key\nManagement" must not be masked
    for ui_text in (
        "Şifre\nDeğiştirme",
        "ŞİFRE\nDEĞİŞTİRME",
        "Parola Sıfırlama",
        "Password Reset",
        "Secret\nMenu",
        "Secret\nManager",
        "Authorization\nSettings",
        "API Key\nManagement",
        "Access Token\nExpiration",
    ):
        sep = {ui_text.find("\n")} if "\n" in ui_text else set()
        hits = [m for m in find_matches(ui_text, sep) if m.category in (Category.PASSWORD, Category.API_KEY)]
        assert not hits, f"Unexpected false positive for {ui_text!r}: {hits}"

    # Non-phone IDs (fatura/takip/dekont no) must not trigger PHONE
    for id_text in ("Fatura No: 5321234567", "Kargo Takip No: 5551234567", "Dekont No: 5421234567"):
        phone_hits = [m for m in find_matches(id_text, set()) if m.category == Category.PHONE]
        assert not phone_hits, f"Unexpected phone match for {id_text!r}"

    # Actual password and API key values beside a label still trigger
    real_pw = [m for m in find_matches("Şifre\nDegistirme123!", {5}) if m.category == Category.PASSWORD]
    assert len(real_pw) == 1
    real_api = [m for m in find_matches("API_KEY: SyntheticToken123", set()) if m.category == Category.API_KEY]
    assert len(real_api) == 1


def test_mask_preview_unmasked_resets_cleanly_on_approved_frame():
    import os
    from PySide6.QtWidgets import QApplication
    from gui_tools import MaskPreview
    from safe_frame import FrameState, SafeOutput

    os.environ.setdefault("QT_QPA_PLATFORM", os.getenv("SSG_STAGE14_QPA", "offscreen"))
    app = QApplication.instance() or QApplication([])
    widget = MaskPreview()
    raw = np.full((120, 200, 3), 180, dtype=np.uint8)
    widget.present_unmasked(raw, captured_at=1.0)
    assert widget._unmasked_preview is True
    assert not widget._image.isNull()

    approved_img = np.full((120, 200, 3), 40, dtype=np.uint8)
    approved_img.setflags(write=False)
    widget.present(SafeOutput(approved_img, FrameState.PROCESSED, frame_id=1, captured_at=2.0, published_at=2.1))
    assert widget._unmasked_preview is False
    assert not widget._image.isNull()
    widget.close()
    app.processEvents()


def test_scroll_preview_does_not_carve_incoming_text_stencil_into_black_mask():
    from regional import scroll_preview

    h, w = 240, 320
    # Dark-mode background (#1e1e1e) with an IBAN masked to pure black at y=100..120
    before = np.full((h, w, 3), 30, dtype=np.uint8)
    # Add two textured non-sensitive anchor regions so shift is valid
    rng = np.random.default_rng(42)
    before[30:55, 20:140] = rng.integers(60, 220, (25, 120, 3), dtype=np.uint8)
    before[160:185, 20:140] = rng.integers(60, 220, (25, 120, 3), dtype=np.uint8)
    masked = before.copy()
    masked[100:122, 150:290] = 0  # black mask at old position

    # Scroll up by 30px and write bright incoming IBAN glyphs at the old mask y=100..122
    shift = (0, -30)
    after = np.full((h, w, 3), 30, dtype=np.uint8)
    after[:h - 30] = before[30:]
    # Simulated bright text glyphs at y=105..115 inside the old mask area
    after[105:115, 160:280:3] = 210

    preview = scroll_preview(before, masked, after, (), shift=shift)
    if preview is not None:
        # The old mask region must NOT contain a stencil of the bright glyphs at y=105..115:
        # every column inside the glyph band must remain uniform (no glyph-vs-background contrast).
        band = preview[105:115, 160:280]
        assert int(band.max()) - int(band.min()) == 0


def test_regularize_mask_boxes_aligns_column_fail_closed():
    from masking import regularize_mask_boxes

    # Simulated jittery OCR boxes in the same table column (varying left, right, height)
    raw = [
        (302, 100, 210, 18),
        (298, 140, 205, 16),
        (305, 180, 222, 20),
        (300, 220, 215, 17),
    ]
    aligned = regularize_mask_boxes(raw, (800, 600))
    assert len(aligned) == 4
    # All share identical left edge, right edge, and height
    assert len({x for x, _, _, _ in aligned}) == 1
    assert len({x + w for x, _, w, _ in aligned}) == 1
    assert len({h for _, _, _, h in aligned}) == 1
    # Fail-closed: every aligned box is a strict superset of its original box
    for (ox, oy, ow, oh), (ax, ay, aw, ah) in zip(raw, aligned):
        assert ax <= ox and ay <= oy and ax + aw >= ox + ow and ay + ah >= oy + oh


def test_iban_viewport_edges_ignores_browser_toolbar_above_table():
    from coverage_checks import _iban_viewport_edges
    from ocr import OcrResult

    h, w = 420, 640
    img = np.full((h, w, 3), 32, dtype=np.uint8)
    # Simulated browser bookmark bar at y=40..56 with colorful icons + text
    img[34:62, :] = (46, 42, 44)
    img[42:54, 210:420:4] = (200, 200, 200)
    img[42:54, 220:232] = (30, 60, 230)  # colorful favicon

    # Three verified IBAN rows below the toolbar (y=120, 170, 220)
    ibans = [
        ("TR91 0001 5001 5800 7292 5642 28", (200, 120, 240, 18)),
        ("TR05 0001 0001 3130 8757 6551 07", (200, 170, 240, 18)),
        ("TR54 0006 2000 1740 0006 2997 08", (200, 220, 240, 18)),
    ]
    blocks = [_ocr_block(text, *box) for text, box in ibans]
    toolbar_block = _ocr_block("kurslar gemini chatgpt", 205, 40, 220, 16)
    res = analyze_sensitive(1, OcrResult(texts=(*blocks, toolbar_block), input_sizes=((w, h),)), (w, h))
    edges = _iban_viewport_edges(1, res.findings, img, (*blocks, toolbar_block))
    assert not edges


def test_extended_keys_landline_and_flat_icon_filter():
    from visual_yolo import _is_flat_ui_icon

    # New real-world secret key formats
    for secret in (
        "hf_" + "A" * 34,
        "glpat-" + "x1Y2z3A4B5C6D7E8F9G0",
        "npm_" + "a1B2c3D4e5F6" * 3,
        "123456789:AA" + "B" * 33,
        "-----BEGIN OPENSSH PRIVATE KEY-----",
    ):
        hits = [m for m in find_matches(secret, set()) if m.category == Category.API_KEY]
        assert len(hits) == 1, f"Missing API key match for {secret!r}"

    # Labelled Turkish landline numbers become CANDIDATE (masked by default)
    landline = [m for m in find_matches("Tel: 0212 456 78 90", set()) if m.category == Category.PHONE]
    assert len(landline) == 1 and landline[0].status == Status.CANDIDATE

    # Tiny 2-tone monochrome UI icon is rejected as a face, while graded grayscale photo is kept
    icon = np.full((40, 40, 3), 30, dtype=np.uint8)
    icon[12:28, 16:24] = 235
    assert _is_flat_ui_icon(icon, (0, 0, 40, 40)) is True

    photo = np.linspace(40, 220, 40 * 40, dtype=np.uint8).reshape(40, 40)
    photo_bgr = np.stack([photo, photo, photo], axis=2)
    assert _is_flat_ui_icon(photo_bgr, (0, 0, 40, 40)) is False


def test_uia_classifier_never_blacks_out_browser_document_viewport():
    from uia_fields import _UIA_DOCUMENT, _UIA_EDIT, classify_uia_element

    region = (0, 0, 1056, 1320)
    # Focused browser Document whose page title contains "IBAN" (narrower than 90% due to sidebar)
    doc = classify_uia_element(
        control_type=_UIA_DOCUMENT,
        is_password=False,
        name="Banka İban Bilgileri - Türkiye Taşkömürü Kurumu",
        automation_id="",
        help_text="",
        screen_rect=(200, 100, 1040, 1280),
        region=region,
    )
    assert doc is None

    # Even an oversized Edit container (>25% of region height/area) must never blackout a whole pane
    huge_edit = classify_uia_element(
        control_type=_UIA_EDIT,
        is_password=False,
        name="IBAN Notları",
        automation_id="",
        help_text="",
        screen_rect=(200, 100, 1000, 900),
        region=region,
    )
    assert huge_edit is None


def test_fast_vertical_scroll_tracking_and_preview():
    from regional import motion_candidate, scroll_preview

    h, w = 900, 400
    rng = np.random.default_rng(7)
    before = np.full((h, w, 3), 24, dtype=np.uint8)
    # Two distinct textured text blocks in the scrollable region
    b1 = (40, 420, 120, 24)
    b2 = (40, 560, 120, 24)
    before[420:444, 40:160] = rng.integers(80, 230, (24, 120, 3), dtype=np.uint8)
    before[560:584, 40:160] = rng.integers(80, 230, (24, 120, 3), dtype=np.uint8)
    masked = before.copy()
    masked[500:520, 180:360] = 0

    # Fast 270px upward scroll (30% new area -> ~70% resolved, previously missed by 200px cap and 0.85 threshold)
    dy = -270
    after = np.full((h, w, 3), 24, dtype=np.uint8)
    after[:h + dy] = before[-dy:]

    texts = (_ocr_block("Satir Bir", *b1), _ocr_block("Satir Iki", *b2))
    assert motion_candidate(before, after, texts) == (0, dy)
    preview = scroll_preview(before, masked, after, texts)
    assert preview is not None


def test_hyphenated_iban_parenthesized_landline_and_url_secrets():
    # Hyphenated TR IBAN
    hyph = [m for m in find_matches("TR91-0001-5001-5800-7292-5642-28", set())
            if m.category == Category.IBAN and m.status == Status.VERIFIED]
    assert len(hyph) == 1 and hyph[0].value == "TR910001500158007292564228"

    # Parenthesized labelled Turkish landlines (no duplicates, no unlabelled FP)
    for sample in ("Tel: (0212) 456 78 90", "Telefon: +90 (312) 456-78-90"):
        hits = [m for m in find_matches(sample, set()) if m.category == Category.PHONE]
        assert len(hits) == 1 and hits[0].status == Status.CANDIDATE
    assert not [m for m in find_matches("(0212) 456 78 90", set()) if m.category == Category.PHONE]

    # URL Basic Auth password masks only the password span
    proto = "https" + "://"
    url_auth = f"{proto}admin:S3cretPass99@api.example.invalid/v1"
    auth_hits = [m for m in find_matches(url_auth, set()) if m.category == Category.PASSWORD]
    assert len(auth_hits) == 1
    assert url_auth[auth_hits[0].start:auth_hits[0].end] == "S3cretPass99"

    # URL query-string secret masks only the secret value, ignoring benign params & placeholders
    url_q = f"{proto}api.example.invalid/data?page=2&api_key=tok_9876543210abcdef&lang=tr"
    q_hits = [m for m in find_matches(url_q, set()) if m.category == Category.API_KEY]
    assert len(q_hits) == 1
    assert url_q[q_hits[0].start:q_hits[0].end] == "tok_9876543210abcdef"

    url_placeholder = f"{proto}api.example.invalid/data?api_key=your_api_key&token=placeholder"
    assert not [m for m in find_matches(url_placeholder, set()) if m.category == Category.API_KEY]


def test_camera_close_people_stay_tracked_when_face_verified_and_pixelate_on_unconfirmed_hold():
    from camera_candidates import YoloInstancePersonTracker, YoloInstanceTrackerConfig
    from masking import boxes_to_mask
    from sam2_tracker import TrackerPrompt

    size = (320, 180)
    target_box = (40, 30, 100, 140)
    bystander_box = (138, 30, 100, 140)  # touches target within 4px proximity halo
    target_mask = boxes_to_mask((target_box,), size)
    bystander_mask = boxes_to_mask((bystander_box,), size)
    target_mask.setflags(write=False)
    bystander_mask.setflags(write=False)

    class FakeYolo:
        is_real_model = False
        def scan(self, frame_id, image, *, include_masks=True, qr_fallback=True):
            hits = [YoloHit(target_box, "person", 0.95, target_mask)]
            if frame_id >= 2:
                hits.append(YoloHit(bystander_box, "person", 0.94, bystander_mask))
            return YoloResult(frame_id, size, tuple(hits))

    class StubFaceVerifier:
        available = True
        def __init__(self):
            self.confirm = True
            self.enrolled = False
        def reset(self):
            self.enrolled = False
        def enroll_from_mask(self, image, mask):
            self.enrolled = True
            return True
        def extract_embeddings_for_persons(self, image, persons):
            if not self.confirm:
                return {}
            # Person 0 matches target (1, 0), Person 1 is bystander (0, 1)
            out = {}
            for idx, _ in enumerate(persons):
                v = np.zeros(4, dtype=np.float32)
                v[0 if idx == 0 else 1] = 1.0
                out[idx] = v
            return out
        def similarity(self, emb):
            return float(emb[0])

    rng = np.random.default_rng(11)
    frame = rng.integers(80, 200, (size[1], size[0], 3), dtype=np.uint8)

    verifier = StubFaceVerifier()
    tracker = YoloInstancePersonTracker(
        YoloInstanceTrackerConfig(allow_bystander_overlap=True, verify_identity_on_overlap=True, max_frame_gap=6),
        is_real_model=False,
        face_verifier=verifier,
    )
    cfg = real_background_camera_privacy_config(style="pixelate", object_style="pixelate", feather=0)
    session = CameraPrivacySession(size, FakeYolo(), tracker, cfg)

    assert session.select_target(1, frame, TrackerPrompt(box=target_box)).reason == "ok"

    # Frame 2: bystander gets close (within proximity halo), but face verifier confirms target ->
    # must NOT trigger black identity_hold; target stays visible while bystander is pixelated.
    out_verified = session.process_frame(2, frame)
    assert out_verified.reason == "ok" and not out_verified.opaque
    assert np.array_equal(out_verified.image[50:120, 50:110], frame[50:120, 50:110])
    assert not np.array_equal(out_verified.image[50:120, 160:220], frame[50:120, 160:220])

    # Frame 3: face verification fails during overlap -> identity_hold triggers using pixelate (not solid black)
    verifier.confirm = False
    out_hold = session.process_frame(3, frame)
    assert out_hold.reason == "identity_hold" and not out_hold.opaque
    assert out_hold.image[50:120, 50:110].any()  # pixelated, not wiped to pure black
    assert not np.array_equal(out_hold.image[50:120, 50:110], frame[50:120, 50:110])


def test_camera_target_leaves_frame_does_not_paint_stuck_black_ghosts():
    from camera_candidates import YoloInstancePersonTracker, YoloInstanceTrackerConfig
    from masking import boxes_to_mask
    from sam2_tracker import TrackerPrompt

    size = (320, 180)
    target_box = (40, 30, 100, 140)
    target_mask = boxes_to_mask((target_box,), size)
    target_mask.setflags(write=False)

    class FakeYolo:
        is_real_model = False
        def scan(self, frame_id, image, *, include_masks=True, qr_fallback=True):
            if frame_id == 1:
                return YoloResult(frame_id, size, (YoloHit(target_box, "person", 0.95, target_mask),))
            # Target left the frame completely (empty room)
            return YoloResult(frame_id, size, ())

    rng = np.random.default_rng(19)
    room = rng.integers(100, 180, (size[1], size[0], 3), dtype=np.uint8)

    tracker = YoloInstancePersonTracker(
        YoloInstanceTrackerConfig(allow_bystander_overlap=True, verify_identity_on_overlap=True, max_frame_gap=6),
        is_real_model=False,
    )
    cfg = real_background_camera_privacy_config(style="invisible", object_style="blur", feather=0)
    session = CameraPrivacySession(size, FakeYolo(), tracker, cfg)
    assert session.select_target(1, room, TrackerPrompt(box=target_box)).reason == "ok"

    # Frame 2 (1 frame after leaving): brief flicker hold uses invisible clean-plate, NOT solid black
    out_grace = session.process_frame(2, room)
    assert not out_grace.opaque and session.target_selected
    assert out_grace.image[50:120, 50:110].any()

    # Frame 5 (>2 frames after leaving): empty room is clean with zero stuck ghost masks
    out_empty = session.process_frame(5, room)
    assert not out_empty.opaque and session.target_selected
    assert out_empty.metrics.masked_ratio == 0.0
    assert np.array_equal(out_empty.image, room)


def test_face_head_zone_disambiguation_and_sam2_negative_bystander_points() -> None:
    from camera_candidates import HybridYoloSam2Tracker
    from face_identity import FaceIdentityVerifier

    size = (320, 240)
    image = np.zeros((size[1], size[0], 3), dtype=np.uint8)

    # Target stands slightly higher; foreground bystander's lower torso overlaps target's head
    target_box = (80, 40, 80, 140)
    bystander_box = (60, 0, 110, 110)  # y=0..110; upper head zone <= 49.5
    target_mask = np.zeros((size[1], size[0]), dtype=bool)
    target_mask[40:180, 80:160] = True
    bystander_mask = np.zeros((size[1], size[0]), dtype=bool)
    bystander_mask[0:110, 60:170] = True

    # Face centered at (115, 70): inside both masks, inside target head zone (70-40=30 <= 63),
    # outside bystander head zone (70-0=70 > 49.5) -> resolves uniquely to target (index 0)
    face_row = np.zeros(15, dtype=np.float32)
    face_row[0:4] = (100.0, 55.0, 30.0, 30.0)
    face_row[14] = 0.88

    class _StubFaceVerifier(FaceIdentityVerifier):
        def __init__(self) -> None:
            self._detector = object()
            self._recognizer = object()
            self._enrolled = None
            self._gallery = []
            self._max_gallery_size = 8

        def _detect_faces_for_boxes(self, img: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> list[np.ndarray]:
            return [face_row.copy()]

        def extract_embedding(self, img: np.ndarray, row: np.ndarray) -> np.ndarray:
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)

    verifier = _StubFaceVerifier()
    persons = [
        (YoloHit(target_box, "person", 0.94, target_mask), target_mask),
        (YoloHit(bystander_box, "person", 0.92, bystander_mask), bystander_mask),
    ]
    embs = verifier.extract_embeddings_for_persons(image, persons)
    assert set(embs.keys()) == {0}

    # Fail-closed check: if both persons' upper head zones contain the face, refuse to assign
    bystander_same_head = (60, 35, 110, 150)
    persons_ambiguous = [
        (YoloHit(target_box, "person", 0.94, target_mask), target_mask),
        (YoloHit(bystander_same_head, "person", 0.92, bystander_mask), bystander_mask),
    ]
    assert verifier.extract_embeddings_for_persons(image, persons_ambiguous) == {}

    # SAM2 prompt check: bystander-exclusive pixels produce negative prompt points (label=0)
    bystander_right_mask = np.zeros((size[1], size[0]), dtype=bool)
    bystander_right_mask[50:190, 140:250] = True  # overlaps right edge of target, distinct person
    yolo = YoloResult(
        1,
        size,
        (
            YoloHit(target_box, "person", 0.95, target_mask),
            YoloHit((140, 50, 110, 140), "person", 0.91, bystander_right_mask),
        ),
    )
    tracker = HybridYoloSam2Tracker.__new__(HybridYoloSam2Tracker)
    prompt = tracker._prompt_from_current_mask(target_mask, size, yolo_result=yolo)
    assert prompt is not None
    assert prompt.point_labels[0] == 1
    assert 0 in prompt.point_labels
    neg_idx = prompt.point_labels.index(0)
    nx, ny = prompt.points[neg_idx]
    assert bool(bystander_right_mask[ny, nx]) and not bool(target_mask[ny, nx])


def test_full_scan_carries_opaque_guard_instead_of_freezing_stream() -> None:
    from ocr import OcrResult
    from regional import Plan, RegionalConfig
    from safe_frame import CaptureSource, SafeFrameManager, Scan
    from sensitive_eval import block

    size = (640, 360)
    source = CaptureSource(1, 1, (0, 0, *size))
    manager = SafeFrameManager(source, regional=RegionalConfig(enabled=True, motion=True), ocr_scale=1.0)

    # Frame 1: email at (60, 110, 180, 20)
    frame1 = np.full((size[1], size[0], 3), 230, dtype=np.uint8)
    frame1[115:124, 68:230:2] = 45
    old = block("export@example.invalid", (60, 110, 180, 20))
    assert manager.queue(1, 0.0) and manager.begin(1)
    assert manager.complete(Scan(1, frame1, False, OcrResult(texts=(old,), elapsed_ms=5.0, input_sizes=(size,)), 30.0))
    assert manager.output().frame_id == 1

    # Frame 2: same stripe pattern recolored in place (unverified) + new unrelated content elsewhere
    frame2 = np.full_like(frame1, 190)
    frame2[115:124, 68:230:2] = 80
    frame2[260:290, 420:520] = (30, 140, 210)
    plan2 = Plan(None, "full")
    assert manager.queue(2, 0.1, plan=plan2) and manager.begin(2)
    assert manager.complete(Scan(2, frame2, False, OcrResult(texts=(), elapsed_ms=5.0, input_sizes=(size,)), 30.0))
    out2 = manager.output()
    # Stream keeps flowing (frame 2 published, no failure) AND old uncertain box stays 100% opaque black
    assert out2.frame_id == 2
    assert out2.failure is None
    assert out2.metrics.guarded_count >= 1
    assert not out2.image[110:130, 60:240].any()
    assert np.all(out2.image[270, 450] == (30, 140, 210))

    # Frame 3: old area is genuinely replaced with completely different flat/new content -> guard lifts cleanly
    frame3 = frame2.copy()
    frame3[105:135, 55:245] = 190
    plan3 = Plan(None, "full")
    assert manager.queue(3, 0.2, plan=plan3) and manager.begin(3)
    assert manager.complete(Scan(3, frame3, False, OcrResult(texts=(), elapsed_ms=5.0, input_sizes=(size,)), 30.0))
    out3 = manager.output()
    assert out3.frame_id == 3
    assert out3.metrics.guarded_count == 0
    assert np.all(out3.image[118, 120] == 190)


def test_dark_mode_iban_scroll_leaves_no_ghost_black_bar() -> None:
    import cv2
    from ocr import OcrResult
    from regional import RegionalConfig
    from safe_frame import CaptureSource, SafeFrameManager, Scan
    from sensitive_eval import block

    size = (800, 400)
    source = CaptureSource(1, 1, (0, 0, *size))
    manager = SafeFrameManager(source, regional=RegionalConfig(enabled=True, motion=True), ocr_scale=1.0)

    # Frame 1: dark-mode table with thin white IBAN text on #121212 background
    f1 = np.full((400, 800, 3), 18, dtype=np.uint8)
    cv2.line(f1, (100, 200), (700, 200), (42, 42, 42), 1)
    cv2.putText(f1, "TR33 0006 1005 1978 6457 8413 26", (210, 224), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)
    b1 = block("TR33 0006 1005 1978 6457 8413 26", (210, 204, 320, 24))
    assert manager.queue(1, 0.0) and manager.begin(1)
    assert manager.complete(Scan(1, f1, False, OcrResult(texts=(b1,), elapsed_ms=5.0, input_sizes=(size,)), 30.0))

    # Frame 2: scrolled up by 50px; old IBAN position now holds a 1px divider line + heading text
    f2 = np.full((400, 800, 3), 18, dtype=np.uint8)
    cv2.line(f2, (100, 150), (700, 150), (42, 42, 42), 1)
    cv2.putText(f2, "TR33 0006 1005 1978 6457 8413 26", (210, 174), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)
    cv2.line(f2, (100, 214), (700, 214), (42, 42, 42), 1)
    cv2.putText(f2, "Doviz Hesap Bilgileri", (210, 224), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)
    b2 = block("TR33 0006 1005 1978 6457 8413 26", (210, 154, 320, 24))
    b3 = block("Doviz Hesap Bilgileri", (210, 204, 220, 24))
    assert manager.queue(2, 0.1) and manager.begin(2)
    assert manager.complete(Scan(2, f2, False, OcrResult(texts=(b2, b3), elapsed_ms=5.0, input_sizes=(size,)), 30.0))

    out2 = manager.output()
    assert out2.frame_id == 2
    assert out2.failure is None
    assert out2.metrics.guarded_count == 0
    # New IBAN position is 100% masked; old IBAN position shows heading cleanly with zero ghost bar
    assert not out2.image[154:178, 210:530].any()
    assert out2.image[204:228, 210:430].max() > 100


def test_scroll_preview_viewport_no_duplicated_rows_or_mask_holes() -> None:
    import cv2
    from regional import motion_candidate, scroll_preview

    h, w = 520, 640
    before = np.full((h, w, 3), 26, dtype=np.uint8)
    # Stationary top browser bar (y=0..60) with textured chrome
    before[0:60, :] = (40, 42, 46)
    cv2.putText(before, "https://example.invalid/accounts", (30, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2)
    # Stationary left sidebar (x=0..44)
    before[60:, 0:44] = (34, 36, 40)
    for sy in range(90, 300, 45):
        cv2.circle(before, (22, sy), 10, (190, 90, 90), -1)
    # Scrollable content inside (x=44..640, y=60..520)
    rows = [
        (120, "Vakiflar Bankasi", "TR91 0001 5001 5800 7292 5642 28"),
        (200, "Ziraat Bankasi", "TR05 0001 0001 3130 8757 6551 07"),
        (280, "Garanti Bankasi", "TR54 0006 2000 1740 0006 2997 08"),
        (360, "GBP", "TR68 0001 5001 5804 8000 6273 92"),
        (440, "EUR", "TR87 0001 5001 5804 8000 9772 20"),
    ]
    texts = []
    for ry, label, val in rows:
        cv2.putText(before, label, (70, ry + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (215, 215, 215), 1)
        cv2.putText(before, val, (300, ry + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (215, 215, 215), 1)
        texts.append(_ocr_block(label, 65, ry, 180, 24))
    masked = before.copy()
    for ry, _, _ in rows:
        masked[ry - 4:ry + 24, 295:610] = 0

    # Scroll down by 90px (content moves UP by 90px); new footer enters at bottom
    dy = -90
    after = before.copy()
    after[60:h + dy, 44:] = before[60 - dy:h, 44:]
    after[h + dy:h, 44:] = 26
    cv2.putText(after, "Footer New Unscanned Content", (90, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (210, 190, 80), 1)
    # Add a small mouse cursor inside a shifted IBAN row to verify zero erosion holes
    cv2.circle(after, (420, 200 + dy + 8), 4, (255, 255, 255), -1)

    assert motion_candidate(before, after, tuple(texts)) == (0, dy)
    preview = scroll_preview(before, masked, after, tuple(texts))
    assert preview is not None
    # 1. Stationary chrome preserved untouched
    np.testing.assert_array_equal(preview[0:60, :], masked[0:60, :])
    np.testing.assert_array_equal(preview[60:, 0:44], masked[60:, 0:44])
    # 2. Shifted IBAN mask stays 100% solid black (zero erosion hole where cursor sat)
    assert not preview[200 + dy - 4:200 + dy + 24, 295:610].any()
    # 3. Newly-revealed bottom strip is clean background (zero duplicated EUR row, zero leaked footer)
    bottom_strip = preview[440:470, 65:610]
    assert int(bottom_strip.max()) < 60


def test_occluded_iban_masked_and_floating_icon_releases_ghost_bar() -> None:
    import cv2
    from coverage_checks import _partial_iban_rows
    from ocr import OcrResult, OcrText
    from regional import RegionalConfig
    from safe_frame import CaptureSource, SafeFrameManager, Scan
    from sensitive_eval import block

    # 1. Occluded grouped IBAN (e.g. end covered by floating accessibility button) is masked standalone
    occ = OcrText("TR87 0001 5001 5804 8000 97", 0.58, ((300, 340), (520, 340), (520, 362), (300, 362)), (300, 340, 220, 22))
    assert len(_partial_iban_rows(1, (occ,), ())) == 1

    # 2. Scrolling an IBAN away from a stationary floating icon leaves zero ghost black bar
    size = (800, 400)
    src = CaptureSource(1, 1, (0, 0, *size))
    m = SafeFrameManager(src, regional=RegionalConfig(enabled=True, motion=True), ocr_scale=1.0)
    f1 = np.full((400, 800, 3), 24, dtype=np.uint8)
    cv2.putText(f1, "TR87 0001 5001 5804 8000 9772 20", (210, 320), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)
    cv2.circle(f1, (525, 312), 16, (180, 100, 20), -1)
    b1 = block("TR87 0001 5001 5804 8000 9772 20", (210, 300, 330, 24))
    assert m.queue(1, 0.0) and m.begin(1)
    assert m.complete(Scan(1, f1, False, OcrResult(texts=(b1,), elapsed_ms=5.0, input_sizes=(size,)), 30.0))

    f2 = np.full((400, 800, 3), 24, dtype=np.uint8)
    cv2.putText(f2, "TR87 0001 5001 5804 8000 9772 20", (210, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)
    cv2.circle(f2, (525, 312), 16, (180, 100, 20), -1)
    b2 = block("TR87 0001 5001 5804 8000 9772 20", (210, 200, 330, 24))
    assert m.queue(2, 0.1) and m.begin(2)
    assert m.complete(Scan(2, f2, False, OcrResult(texts=(b2,), elapsed_ms=5.0, input_sizes=(size,)), 30.0))
    out2 = m.output()
    assert out2.metrics.guarded_count == 0
    assert not out2.image[200:224, 210:540].any()


def test_scroll_preview_erases_fixed_widget_before_shift_and_rejects_giant_void() -> None:
    import cv2
    from regional import scroll_preview

    h, w = 600, 640
    before = np.full((h, w, 3), 30, dtype=np.uint8)
    before[:70, :] = (42, 44, 48)
    cv2.putText(before, "Browser Chrome Bar", (30, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2)
    texts = []
    for i in range(4):
        ry = 130 + i * 100
        cv2.putText(before, f"Account Row {i + 1}", (60, ry + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 2)
        texts.append(_ocr_block(f"Account Row {i + 1}", 55, ry, 210, 28))
    cv2.rectangle(before, (430, 520), (610, 575), (45, 160, 55), -1)
    cv2.putText(before, "Asistan", (465, 555), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    dy = -80
    after = before.copy()
    after[70:h + dy, :] = before[70 - dy:h, :]
    after[h + dy:h, :] = 30
    cv2.rectangle(after, (430, 520), (610, 575), (45, 160, 55), -1)
    cv2.putText(after, "Asistan", (465, 555), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    preview = scroll_preview(before, before.copy(), after, tuple(texts), (0, dy))
    assert preview is not None
    ghost = preview[440:495, 430:610]
    assert int(np.count_nonzero((ghost[:, :, 1] > 120) & (ghost[:, :, 0] < 70))) == 0
    real = preview[525:570, 440:600]
    assert int(np.count_nonzero((real[:, :, 1] > 120) & (real[:, :, 0] < 70))) > 2000

    big_dy = -260
    after_big = before.copy()
    after_big[70:h + big_dy, :] = before[70 - big_dy:h, :]
    after_big[h + big_dy:h, :] = 30
    assert scroll_preview(before, before.copy(), after_big, tuple(texts), (0, big_dy)) is None


def test_motion_input_ignores_stationary_browser_chrome_and_stays_regional() -> None:
    import cv2
    from regional import RegionalConfig, choose_regions, motion_input

    h, w = 800, 800
    before = np.full((h, w, 3), 32, dtype=np.uint8)
    before[:110, :] = (40, 42, 46)
    cv2.putText(before, "Tabs & Address Bar", (40, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220, 220, 220), 2)
    before[740:, :] = (24, 24, 28)
    cv2.putText(before, "Taskbar 12:34", (40, 778), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2)
    texts = [_ocr_block("Tabs & Address Bar", 35, 38, 290, 36)]
    for i in range(4):
        ry = 180 + i * 110
        cv2.putText(before, f"Row Content {i + 1}", (80, ry + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (235, 235, 235), 2)
        texts.append(_ocr_block(f"Row Content {i + 1}", 75, ry, 230, 30))

    dy = -80
    after = before.copy()
    after[110:740 + dy, :] = before[110 - dy:740, :]
    after[740 + dy:740, :] = 32
    cv2.putText(after, "Newly Revealed Row", (80, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (235, 235, 235), 2)

    changes, retained = motion_input(before, after, tuple(texts), (0, dy))
    plan = choose_regions(changes, retained, RegionalConfig(enabled=True, motion=True))
    assert plan.regions is not None and plan.reason == "regional"
    assert sum(rw * rh for _, _, rw, rh in plan.regions) < w * h * 0.40
    assert any(t.text == "Tabs & Address Bar" and t.bounds == (35, 38, 290, 36) for t in retained)


def test_masks_vanish_same_frame_when_iban_or_face_replaced_by_new_ui() -> None:
    import cv2
    from ocr import OcrResult
    from regional import RegionalConfig
    from safe_frame import CaptureSource, SafeFrameManager, Scan
    from sensitive_eval import block

    size = (800, 400)
    src = CaptureSource(1, 1, (0, 0, *size))
    m = SafeFrameManager(src, regional=RegionalConfig(enabled=True, motion=True), yolo=True, ocr_scale=1.0)

    # Frame 1: IBAN inside a colored badge (triggers old_ink=None) + a YOLO face
    f1 = np.full((400, 800, 3), 26, dtype=np.uint8)
    cv2.circle(f1, (95, 105), 35, (140, 175, 220), -1)
    cv2.rectangle(f1, (200, 195), (560, 232), (65, 55, 45), -1)
    cv2.rectangle(f1, (200, 195), (560, 232), (110, 95, 80), 2)
    cv2.putText(f1, "TR33 0006 1005 1978 6457 8413 26", (212, 222), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1)
    b1 = block("TR33 0006 1005 1978 6457 8413 26", (200, 195, 360, 37))
    yolo1 = YoloResult(1, size, (YoloHit((50, 60, 90, 90), "face", 0.95),))
    assert m.queue(1, 0.0) and m.begin(1)
    assert m.complete(Scan(1, f1, False, OcrResult(texts=(b1,), elapsed_ms=5.0, input_sizes=(size,)), 30.0, yolo=yolo1))
    assert m.output().metrics.mask_count >= 2

    # Frame 2: Tab switched / scrolled away -> replaced by completely different non-sensitive UI banner
    f2 = np.full((400, 800, 3), 26, dtype=np.uint8)
    cv2.rectangle(f2, (180, 180), (620, 250), (35, 90, 140), -1)
    cv2.putText(f2, "Genel Duyurular ve Haberler", (215, 225), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (245, 245, 245), 2)
    b2 = block("Genel Duyurular ve Haberler", (210, 200, 360, 30))
    yolo2 = YoloResult(2, size, ())
    assert m.queue(2, 0.1) and m.begin(2)
    assert m.complete(Scan(2, f2, False, OcrResult(texts=(b2,), elapsed_ms=5.0, input_sizes=(size,)), 30.0, yolo=yolo2))
    out2 = m.output()
    # Both IBAN mask and face mask must vanish on frame 2 immediately (zero lingering masks!)
    assert out2.frame_id == 2
    assert out2.metrics.mask_count == 0
    assert out2.metrics.guarded_count == 0
    assert not m.approved.has_transition_masks
    np.testing.assert_array_equal(out2.image, f2)
